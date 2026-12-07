"""ThaiSLM tts — FastAPI micro-service: text → speech (WAV). Speech v4 (models/Speech-model-v4-TTS: ThonburianTTS fine-tuned, TTS-Lab/).

  POST /v1/speak   {text | pieces, voice?, emotion?, intensity?, speed?, gap_s?}  → audio/wav
                   voice      male | female (or a profile id such as male_2); default male
                   emotion    neutral (default) | happy | sad | angry | fear | disgust | surprise  (the 7 FER2013 classes; no emotion = neutral)
                              | auto = read the sentence (text_emotion.py lexicon; no cue → fallback_emotion, e.g. the face emotion, else neutral)
                   intensity  0..1 (default 0.5; 0 = neutral; subtle at the default)
                   pieces     [{text, emotion?, intensity?}, …] → one waveform (e.g. a sentence with a happy part and a surprised part)
                   text       "…" / "___" / "[?]" = a sign the system could not read → a natural pause or soft hum, never a guessed word
  GET  /v1/voices · GET /v1/health
  GET  /health/live   200 while the process runs (Docker / orchestrator liveness)
  GET  /health/ready  200 once the voice is loaded AND warmed, else 503 {"detail": "starting", "state": syncing|loading|warming|failed}
Lifecycle (phase 4 · latency opt2): the server answers at once; the model is copied to the model-cache volume (modules/model_sync.py),
loaded and warmed in a background thread, and only then is the service ready. A /v1/speak that arrives before that waits (at most
SPEECH_READY_WAIT_S, at most SPEECH_READY_QUEUE requests) instead of failing; beyond that it gets an explained 503 with Retry-After.
Engine: the v4 model on a CUDA GPU (SPEECH_MODEL = the mounted model folder; rollback to v3 = mount models/Speech-model-v3-TTS, its voices are
mapped and the emotion is ignored); MMS-TTS Thai (VITS, CPU) when there is no GPU, or for the one request where the GPU fails (out of memory) —
so the speak button always answers.
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path as _P

_ps = _P(__file__).resolve().parents
_root = _ps[2] if len(_ps) > 2 else _ps[-1]
if (_root / "modules").is_dir() and str(_root) not in sys.path:      # running from the repository (no Docker)
    sys.path.insert(0, str(_root))

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from modules.model_sync import local_copy
from modules.tts import speakable, synthesize_wav_bytes, wav_bytes

log = logging.getLogger("tts")
SPEECH_MODEL = _P(os.environ.get("SPEECH_MODEL", _root / "models" / "Speech-model-v4-TTS"))
SPEECH_DEVICE = os.environ.get("SPEECH_DEVICE", "auto")          # auto | cpu (cpu = MMS voice only) | cpu-v4 (v4 on the CPU, for a laptop)
MIX_DIR = _P(os.environ.get("SPEECH_MIX_DIR", _root / "TTS-Lab" / "emo_ref"))   # speech_mix.py + policy.json + refs_final.csv (+ refs_final/*.flac)
SPEECH_NFE = int(os.environ.get("SPEECH_NFE", "0"))                    # 0 = the model default (config.json: 7 EPSS steps since phase 4; 16 = the old setting)
SPEECH_SWAY = os.environ.get("SPEECH_SWAY", "")                        # "" = the model default (config.json default_sway: -1 since phase 4; 0 = the old setting)
SPEECH_CFG_UNTIL = os.environ.get("SPEECH_CFG_UNTIL", "")              # "" = guidance on every step; e.g. 0.5 = skip the unconditional pass for t >= 0.5 (~-17 %, emotion strength not verified)
USE_MIX = os.environ.get("SPEECH_MIX", "1") != "0"                  # 1 (default): per-emotion method of policy.json (emotional reference / PSOLA); 0: plain v4
# latency opt3: torch.compile (inductor) of the DiT, built in the background AFTER ready and swapped in when warm — the same model, steps and
# settings, ~-26 % per sentence on the RTX 2050 (fused elementwise kernels). Needs a C compiler (gcc in the image) for Triton; compiled kernels
# are cached on the model-cache volume (first build ~150 s, later starts ~30 s, both in the background). 0 = eager only (the old behaviour).
SPEECH_COMPILE = os.environ.get("SPEECH_COMPILE", "1") != "0"
if SPEECH_COMPILE and os.environ.get("MODEL_CACHE") and "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(os.environ["MODEL_CACHE"], "inductor-tts")
EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
V3_VOICES = {"male": "masculine_1", "female": "feminine_1"}      # a v3 model folder has no "male"/"female" profile
_E = {}
_LOCK = threading.Lock()                                          # one synthesis at a time on the GPU
_READY = threading.Event()
_STATE = dict(state="starting", since=time.time(), steps={})
READY_WAIT_S = float(os.environ.get("SPEECH_READY_WAIT_S", "15"))   # a request during start-up waits this long for the voice, then 503
READY_QUEUE = int(os.environ.get("SPEECH_READY_QUEUE", "4"))        # at most this many requests wait; more → 503 at once (no unbounded queue)
_waiting = threading.BoundedSemaphore(READY_QUEUE)


def _step(state):
    now = time.time()
    _STATE["steps"][_STATE["state"]] = round(now - _STATE["since"], 2)
    _STATE.update(state=state, since=now)
    log.warning("tts state → %s %s", state, _STATE["steps"])


def engine():
    """The speech model, loaded once and warmed (reference prompts, kernels); None when there is no GPU (or no model files) → the CPU voice answers."""
    if "e" not in _E:
        _E["e"] = None
        try:
            import torch
            dev = "cuda" if (SPEECH_DEVICE != "cpu" and torch.cuda.is_available()) else ("cpu" if SPEECH_DEVICE == "cpu-v4" else None)   # cpu-v4: the v4 voice on the CPU (slow, ~20 s per sentence; for trying it on a laptop)
            md = _E.get("dir", SPEECH_MODEL)                       # the verified copy on the model-cache volume (or the mounted folder)
            if dev and (md / "model.safetensors").exists():
                sys.path.insert(0, str(md))
                from tts import Speech                              # noqa: E402  (tts.py ships inside the model folder)
                e = Speech(md, device=dev, warm=False)               # warm=False: the constructor's own warm-up needs refs/male.wav (not in the repo); we warm below
                if SPEECH_NFE:
                    e.nfe = SPEECH_NFE
                if SPEECH_SWAY:
                    e.sway = float(SPEECH_SWAY)
                if SPEECH_CFG_UNTIL and hasattr(e, "cfg_until"):
                    e.cfg_until = float(SPEECH_CFG_UNTIL)
                log.info("speech sampler: nfe=%s sway=%s epss=%s cfg_until=%s lean_import=%s", e.nfe, e.sway, getattr(e, "epss", True),
                         getattr(e, "cfg_until", 1.0), getattr(getattr(e, "_f5", None), "lean", False))
                _step("warming")
                rec = _record_calls(e) if SPEECH_COMPILE and dev == "cuda" else None
                mix = _load_mix(e)
                plain_ok = True
                if mix is None or os.environ.get("SPEECH_WARM_PLAIN") == "1":   # plain v4 answers the requests → warm it with the real settings
                    try:
                        for v in ("male", "female"):
                            e.say("สวัสดีครับ วันนี้อากาศดี", voice=_profile_of(e, v))
                        if getattr(e, "tags", None):
                            e.say("ดีใจจัง", voice=_profile_of(e, "male"), emotion="happy", intensity=0.5)
                    except FileNotFoundError:                       # refs/*.wav are not in the repo (only on the GPU box): plain v4 cannot speak
                        log.warning("v4 default references (models/Speech-model-v4-TTS/refs) missing — plain v4 unavailable")
                        plain_ok = False
                # opt2: with the mix loaded every male / female request goes through it (seeded), so phase 4's plain-voice warm-up (three more
                # sentences before the mix, ~3 s) warmed a path production does not use; the mix warm-up covers the GPU kernels.
                if rec is not None:
                    _E["calls"] = rec()                              # stop recording: the warm-up's real DiT inputs, for _compile_later
                if plain_ok or mix is not None:
                    _E["e"], _E["mix"] = e, mix
                else:
                    _E["e"] = None
        except Exception:                                           # noqa: BLE001  (missing f5-tts, OOM at load …)
            log.exception("speech model not available — CPU voice")
            _E["e"] = None
    return _E["e"]


def _load_mix(e):
    """MixSpeech on top of the loaded v4 model (weights unchanged); None when its files are missing or it fails to start (plain v4 then answers)."""
    if not (USE_MIX and getattr(e, "tags", None) and (MIX_DIR / "speech_mix.py").exists() and (MIX_DIR / "refs_final.csv").exists()):
        return None
    import csv
    with open(MIX_DIR / "refs_final.csv", encoding="utf-8") as f:
        missing = [r["path"] for r in csv.DictReader(f) if not (MIX_DIR / r["path"]).exists()]
    if missing:                                                     # the THAI-SER reference clips are local-only (not in git): get them from TTS-Lab/emo_ref
        log.warning("speech mix off: %d reference clips missing under %s (e.g. %s) — plain v4", len(missing), MIX_DIR, missing[0])
        return None
    try:
        sys.path.insert(0, str(MIX_DIR))
        from speech_mix import MixSpeech                            # noqa: E402
        m = MixSpeech(e.dir, refs=MIX_DIR / "refs_final.csv", policy=MIX_DIR / "policy.json", device=e.dev, speech=e)
        m.say("สวัสดีครับ วันนี้อากาศดี", voice="male"); m.say("ดีใจจัง", voice="female", emotion="happy", intensity=0.5)
        _precache_refs(e)
        return m
    except Exception:                                               # noqa: BLE001
        log.exception("speech mix not available — plain v4")
        return None


def _record_calls(e, keep=4):
    """latency opt3: watch the DiT during the start-up warm-up and keep copies of a few of its real inputs (different lengths / guidance
    flags). _compile_later replays them through the compiled DiT in the background, so compiling never runs inside a user's request.
    Returns stop() → the recorded [(kwargs), …]."""
    import torch
    calls, seen = [], set()

    def hook(_mod, args, kwargs):
        if args or len(calls) >= keep:
            return
        x = kwargs.get("x")
        key = (tuple(x.shape) if torch.is_tensor(x) else None,) + tuple(sorted((k, v) for k, v in kwargs.items() if isinstance(v, bool)))
        if key in seen:
            return
        seen.add(key)
        calls.append({k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()})

    h = e.model.transformer.register_forward_pre_hook(hook, with_kwargs=True)

    def stop():
        h.remove()
        return calls
    return stop


def _compile_later(e, calls):
    """latency opt3: build torch.compile(DiT) next to the running eager model (no lock: the DiT's text cache is per thread and its weights are
    only read here), check it against eager on a recorded input, then swap it in between two requests. Anything unexpected → eager stays.
    After the swap a call the warm-up did not cover runs eager instead of recompiling (no multi-second stall inside a request)."""
    import shutil
    import torch
    if not calls or e.dev != "cuda" or not (shutil.which("gcc") or shutil.which("cc")):
        log.warning("speech compile skipped (calls=%d dev=%s compiler=%s) — eager DiT", len(calls or []), e.dev, bool(shutil.which("gcc") or shutil.which("cc")))
        return
    # 2026-12-04: the build runs at the lowest CPU priority with few compile workers. At full priority its inductor workers took up to ~7 cores
    # for 1-3 min right after `compose up` — exactly when the first user signs: sign-api's face calls timed out (every overlay call failed)
    # and translates slowed down. Niced, it only uses idle CPU (the compile ends later; the kernels and the swap are unchanged).
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 19)      # Linux: per thread; the compile workers it starts inherit it
    except Exception:                                               # noqa: BLE001
        pass
    try:
        import torch._inductor.config as _icfg
        _icfg.compile_threads = max(1, int(os.environ.get("SPEECH_COMPILE_THREADS", "2")))
    except Exception:                                               # noqa: BLE001
        pass
    t0 = time.time()
    try:
        tr = e.model.transformer
        comp = torch.compile(tr, dynamic=True)
        with torch.inference_mode():
            for _ in range(2):                                      # 1st pass compiles (or loads the cache), 2nd proves no recompilation is left
                for k in calls:                                     # each input twice: the first step of a sentence (text cache empty) and the later ones (cached)
                    tr.clear_cache(); comp(**k); comp(**k)
            k = max(calls, key=lambda c: c["x"].shape[1])
            tr.clear_cache(); a = tr(**k).float()
            tr.clear_cache(); b = comp(**k).float()
            tr.clear_cache()
        torch.cuda.synchronize()
        rel = float((a - b).norm() / a.norm().clamp_min(1e-6))
        if not torch.isfinite(b).all() or rel > 0.05:                # fp16 kernel-order noise is ~1e-3; anything larger = a broken build
            log.warning("speech compile rejected (rel diff %.4f) — eager DiT", rel)
            return
        with _LOCK:                                                 # between two requests
            e.model.transformer = comp
            torch.compiler.set_stance("eager_on_recompile")
        log.warning("speech DiT compiled in %.1f s (rel diff vs eager %.5f, %d warm-up inputs) — swapped in", time.time() - t0, rel, len(calls))
    except Exception:                                               # noqa: BLE001  (no Triton / compiler error / OOM: keep the eager DiT)
        log.exception("speech compile failed after %.1f s — eager DiT", time.time() - t0)
        try:
            torch.cuda.empty_cache()
        except Exception:                                           # noqa: BLE001
            pass


def _precache_refs(e):
    """Text-independent conditioning, once: every reference voice of the mix (THAI-SER clips + profiles) is trimmed / resampled / moved to the
    GPU now instead of inside the first sentence that uses that speaker × emotion, and the Praat (PSOLA) library of the emotion layer is
    imported. The same tensors as before — only computed earlier."""
    t0, n = time.time(), 0
    for v in list(e.voices):
        try:
            e._voice(v)
            n += 1
        except Exception:  # noqa: BLE001  (a missing reference file: that voice stays lazy, as before)
            pass
    try:
        import numpy as np
        from tts import emotionize
        emotionize(0.3 * np.sin(np.linspace(0, 2 * np.pi * 120, 24000)).astype(np.float32), "happy", 0.5)
    except Exception:  # noqa: BLE001
        pass
    log.warning("reference conditioning cached: %d voices in %.1f s", n, time.time() - t0)


def _profile_of(e, voice: str) -> str:
    p = voice if voice in e.voices else V3_VOICES.get(voice, voice)
    if p not in e.voices:
        raise HTTPException(400, f"unknown voice {voice!r}; use male | female | {list(e.voices)}")
    return p


def _profile(voice: str) -> str:
    e = engine()
    return _profile_of(e, voice) if e is not None else voice


class _Steps:
    """/speak advanced setting: this request's ODE steps (NFE) instead of the model default, restored afterwards. None = untouched (the default
    path is byte-for-byte the old one). Used inside _LOCK, so no other request sees the change."""
    def __init__(self, e, nfe):
        self.e, self.nfe, self.old = e, nfe, None

    def __enter__(self):
        if self.nfe:
            self.old, self.e.nfe = self.e.nfe, self.nfe

    def __exit__(self, *a):
        if self.old is not None:
            self.e.nfe = self.old


@lru_cache(maxsize=512)
def _cached(pieces: tuple, profile: str, speed: float, gap_s: float, nfe: int | None = None) -> tuple[bytes, str]:
    """Greetings and short daily sentences repeat a lot. pieces = ((text, emotion, intensity), …). Returns (wav, engine name)."""
    e = engine()
    if e is not None:
        try:
            m = _E.get("mix")
            if m is not None and profile in m.pol["voices"]:       # per-emotion method (TTS-Lab/emo_ref/policy.json); neutral pieces use the same speaker
                import numpy as np
                with _LOCK, _Steps(e, nfe):
                    parts = []
                    for t, emo, inten in pieces:
                        _t0 = time.time()
                        y, sr = m.say(t, voice=profile, emotion=None if emo == "neutral" else emo, intensity=inten, speed=speed, gap_s=gap_s)
                        log.info("speak %.1fs voice=%s emotion=%s method=%s tries=%s problem=%s len=%d", time.time() - _t0, profile, emo,
                                 m.last.get("method"), m.last.get("tries"), m.last.get("problem"), len(t))
                        parts += [y, np.zeros(int(0.12 * sr), np.float32)]
                return wav_bytes(np.concatenate(parts[:-1]), sr), "thonburian-v4-mix"
            with _LOCK, _Steps(e, nfe):
                if getattr(e, "tags", None) and (len(pieces) > 1 or pieces[0][1] != "neutral"):
                    y, sr = e.say(list(pieces), voice=profile, speed=speed, gap_s=gap_s)
                else:                                               # neutral text (or a v3 folder: no emotion tags) → one string
                    y, sr = e.say(" ".join(t for t, _, _ in pieces), voice=profile, speed=speed, gap_s=gap_s)
            return wav_bytes(y, sr), "thonburian-v4"
        except RuntimeError:                                        # CUDA out of memory / device error → this request on CPU
            log.exception("GPU synthesis failed — CPU voice for this request")
            import torch
            torch.cuda.empty_cache()
    txt = " ".join(re.sub(r"\[\?\]|_+|…", " ", t).strip() for t, _, _ in pieces)
    emo, inten = next(((emo, i) for _, emo, i in pieces if emo != "neutral"), ("neutral", 0.0))
    return synthesize_wav_bytes(txt.strip(), emo, inten), "mms-cpu"


app = FastAPI(title="ThaiSLM tts", version="12.0")


class Piece(BaseModel):
    text: str
    emotion: str | None = None
    intensity: float | None = Field(None, ge=0.0, le=1.5)


class SpeakRequest(BaseModel):
    text: str | None = None
    pieces: list[Piece] | None = None
    voice: str = "male"
    emotion: str | None = None        # none = neutral; "auto" = read the sentence (lexicon), fallback_emotion if no cue
    fallback_emotion: str | None = None
    intensity: float = Field(0.5, ge=0.0, le=1.5)
    speed: float = Field(1.0, ge=0.6, le=1.5)
    gap_s: float = Field(0.8, ge=0.2, le=2.0)
    nfe: int | None = Field(None, ge=4, le=32)  # /speak advanced setting: ODE steps for this request; none = the model default (12)


def _mms():
    try:
        t0 = time.time()
        synthesize_wav_bytes("สวัสดี")
        log.warning("MMS-TTS fallback voice loaded in %.1f s", time.time() - t0)
    except Exception:                                               # noqa: BLE001  (MMS not downloaded: the v4 voice may still work)
        log.exception("MMS-TTS fallback voice not available")


def _boot():
    """Container start → copy/verify the model on the cache volume → load → warm → ready. The MMS fallback voice is loaded before ready only
    when it IS the voice (no GPU); next to the GPU voice it loads after ready, later, in this thread (a GPU failure before then loads it on
    demand — the fallback still answers)."""
    try:
        _step("syncing")
        _E["dir"] = local_copy(SPEECH_MODEL, label="speech", log=log.warning)
        _step("loading")
        e = engine()
        if e is None:
            _step("loading_cpu_voice")
            _mms()
        _step("ready")
        _READY.set()
        if e is not None and _E.get("calls"):
            threading.Thread(target=_compile_later, args=(e, _E.pop("calls")), name="tts-compile", daemon=True).start()
        if e is not None and os.environ.get("SPEECH_MMS_PRELOAD", "1") != "0":
            time.sleep(float(os.environ.get("SPEECH_MMS_DELAY_S", "20")))      # after the other services' start-up, not during it
            _mms()
    except Exception:                                               # noqa: BLE001
        log.exception("tts start-up failed")
        _step("failed")


@app.on_event("startup")
def warm():
    threading.Thread(target=_boot, name="tts-boot", daemon=True).start()


def _not_ready():
    return JSONResponse(dict(detail="starting", state=_STATE["state"], seconds_in_state=round(time.time() - _STATE["since"], 1)),
                        status_code=503, headers={"Retry-After": "3"})


@app.get("/health/live")
def health_live():
    return dict(ok=_STATE["state"] != "failed", state=_STATE["state"])


@app.get("/health/ready")
def health_ready():
    if not _READY.is_set():
        return _not_ready()
    return dict(ok=True, state=_STATE["state"], startup_s=_STATE["steps"])


@app.get("/v1/health")
def health():
    if not _READY.is_set():
        return _not_ready()
    e = _E.get("e")
    return dict(ok=True, engine="thonburian-v4" if e is not None else "mms-cpu", device=getattr(e, "dev", "cpu"), model=SPEECH_MODEL.name,
                voices=["male", "female"], emotions=EMOTIONS if getattr(e, "tags", None) else ["neutral"], startup_s=_STATE["steps"])


@app.post("/v1/warm")
def warm_gpu():
    """Phase 4: raise the laptop GPU's clocks just before a sentence arrives (the web calls this when it sends the early sign request, ~0.6 s
    before the text is known). One throwaway transformer pass on zeros (no random numbers drawn, no cache touched); skipped while a real
    synthesis holds the GPU. Measured: after 8 s idle a new sentence took 0.86 s instead of 0.71 s warm."""
    e = _E.get("e")
    if not _READY.is_set():
        return dict(ok=False, reason="starting")
    if e is None or getattr(e, "dev", "cpu") != "cuda":
        return dict(ok=False, reason="no gpu voice")
    if not _LOCK.acquire(blocking=False):
        return dict(ok=False, reason="busy")
    try:
        import torch
        t0 = time.time()
        m = e.model
        dt = next(m.parameters()).dtype
        with torch.inference_mode():
            x = torch.zeros(1, 400, m.num_channels, device="cuda", dtype=dt)
            m.transformer(x=x, cond=x, text=torch.zeros(1, 40, dtype=torch.long, device="cuda"), time=torch.tensor(0.5, device="cuda", dtype=dt),
                          mask=None, cfg_infer=True, cache=False)
            torch.cuda.synchronize()
        return dict(ok=True, ms=round((time.time() - t0) * 1000, 1))
    finally:
        _LOCK.release()


@app.get("/v1/voices")
def voices():
    if not _READY.is_set():
        return _not_ready()
    e = engine()
    return dict(voices=["male", "female"], profiles={k: v["voice_profile"] for k, v in e.voices.items() if "__" not in k} if e is not None else {}, emotions=EMOTIONS)


def _piece(text: str, emotion: str | None, intensity: float | None, default_i: float, fallback: str | None = None) -> tuple[str, str, float]:
    emo = (emotion or "neutral").lower()
    if emo == "auto":                                                # read the meaning of the sentence (text_emotion.py); no cue → the face emotion, else neutral
        from text_emotion import detect                              # noqa: E402
        emo = detect(text)[0] or (fallback or "neutral").lower()
        if emo == "auto":
            emo = "neutral"
    if emo not in EMOTIONS and emo != "curious":
        raise HTTPException(400, f"unknown emotion {emotion!r}; use one of {EMOTIONS}")
    # the Thai voices cannot read Latin script: fingerspelled letters / names (A–Z, a–z: "J A C K", "jack") are read by their Thai letter
    # names ("เจ เอ ซี เค") — the same rule as modules/tts.speakable, applied here so the v4 GPU voice and the MMS fallback both get it
    return speakable(text).strip(), emo, round(float(default_i if intensity is None else intensity), 2)


@app.post("/v1/speak")
def speak(req: SpeakRequest):
    if not _READY.is_set():                                         # start-up: a bounded wait, then an explained 503 (never an unbounded queue)
        if not _waiting.acquire(blocking=False):
            return _not_ready()
        try:
            if not _READY.wait(READY_WAIT_S):
                return _not_ready()
        finally:
            _waiting.release()
    raw = [_piece(p.text, p.emotion or req.emotion, p.intensity, req.intensity, req.fallback_emotion) for p in req.pieces] if req.pieces else \
          [_piece(req.text or "", req.emotion, None, req.intensity, req.fallback_emotion)]
    pieces = tuple(p for p in raw if p[0].replace("[?]", "").replace("…", "").replace("_", "").strip())
    if not pieces:
        raise HTTPException(400, "nothing to say")                    # empty, or only gaps
    if sum(len(p[0]) for p in pieces) > 400:
        raise HTTPException(413, "text too long")
    wav, used = _cached(pieces, _profile(req.voice), round(req.speed, 2), round(req.gap_s, 2), *((req.nfe,) if req.nfe else ()))
    return Response(wav, media_type="audio/wav", headers={"X-Engine": used, "X-Emotion": ",".join(p[1] for p in pieces)})


# ---- /speak advanced setting: the OpenAI voice (openai_voice.py). Independent of the local voice: no _READY wait, no GPU lock.
class OpenAISpeak(BaseModel):
    text: str
    voice: str = "marin"
    emotion: str | None = None
    intensity: float = Field(0.5, ge=0.0, le=1.5)


_OA_CACHE: dict[tuple, bytes] = {}                                   # finished sentences (PCM), so a replay costs no API call


@app.get("/v1/openai/status")
def openai_status():
    import openai_voice as ov
    return dict(ok=bool(ov.key()), model=ov.MODEL, voices=ov.VOICES)


@app.post("/v1/speak/openai/stream")
def speak_openai_stream(req: OpenAISpeak):
    """Raw PCM16 mono 24 kHz, streamed as the model speaks (first sound ~1.8 s instead of ~4.5 s for the whole sentence)."""
    import openai_voice as ov
    if not ov.key():
        raise HTTPException(503, "OPENAI_API_KEY is not set")
    if req.voice not in ov.ALL_VOICES:
        raise HTTPException(400, f"unknown voice {req.voice!r}")
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "nothing to say")
    if len(text) > 400:
        raise HTTPException(413, "text too long")
    emo = (req.emotion or "neutral").lower()
    if emo not in EMOTIONS:
        raise HTTPException(400, f"unknown emotion {req.emotion!r}")
    k = (text, req.voice, emo, round(req.intensity, 2))
    headers = {"X-Sample-Rate": str(ov.SR), "X-Engine": ov.MODEL, "X-Emotion": emo, "X-Accel-Buffering": "no", "Cache-Control": "no-store"}
    if k in _OA_CACHE:
        return Response(_OA_CACHE[k], media_type="application/octet-stream", headers=headers)
    try:
        chunks = ov.stream(text, req.voice, emo, req.intensity)
        first = next(chunks)                                          # fail before the 200 is sent (key, quota, network)
    except Exception as e:  # noqa: BLE001
        log.warning("openai voice failed: %s", e)
        raise HTTPException(502, f"OpenAI: {e}")

    def body():
        got = bytearray(first)
        yield first
        try:
            for c in chunks:
                got += c
                yield c
        except Exception as e:  # noqa: BLE001  (mid-sentence failure: the browser keeps what it got)
            log.warning("openai voice stream broke: %s", e)
            return
        if len(_OA_CACHE) >= 128:
            _OA_CACHE.pop(next(iter(_OA_CACHE)))
        _OA_CACHE[k] = bytes(got)

    return StreamingResponse(body(), media_type="application/octet-stream", headers=headers)
