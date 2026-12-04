"""ThaiSLM sign-api — FastAPI micro-service: landmarks (or a video) → Thai words / sentence (+ speech via the tts service).

  POST /v1/translate         JSON {frames:[{t, pose, lh, rh, face, bs}], width, height, vocab?, llm?, speak?, face_question?, face_baseline?}
                             (browser / phone MediaPipe; the phone sends it with Content-Encoding: gzip)
  POST /v1/translate/video   multipart file=<video>  (?vocab=conversation&llm=1&speak=0&face_question=0)          (server MediaPipe)
  …/stream                   the same two endpoints as NDJSON: {"stage", "p"} progress lines, then {"result": …}
  WS   /v1/live              v10 streaming: {"hw": [H, W], "vocab"?, "alphabet"?} once, then one {t, pose, lh, rh, face, bs} per camera
                             frame → {"partial": [{word, status, p}], "confirmed": [{word, status, t0, t1, latency, p}]} whenever
                             the words change (the web's filter shows a word below its threshold as [?]);
                             {"end": true} → the rest is confirmed ({"final": true, …}). Settings = <model>/spotting.json "stream".
  GET  /v1/health · /v1/info · /v1/vocab

Stateless (model files are read-only, mounted at /app/models) → scale horizontally: `docker compose up --scale sign-api=3`.
Inference = ONNX Runtime + NumPy (no PyTorch). The language layer uses OpenAI when OPENAI_API_KEY is set, otherwise rules.
"""
from __future__ import annotations

import sys
from pathlib import Path as _P

_ps = _P(__file__).resolve().parents
_root = _ps[2] if len(_ps) > 2 else _ps[-1]
if (_root / "modules").is_dir() and str(_root) not in sys.path:      # running from the repository (no Docker)
    sys.path.insert(0, str(_root))

import base64
import re
import json
import logging
import os
import queue
import tempfile
import threading
import time
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from modules.pipeline import SignPipeline
from modules.utils import read_json
if __package__:
    from .request_cache import save_request
else:
    from request_cache import save_request

from modules.model_sync import local_copy

# opt2: the mounted model folders are read from their verified copy on the model-cache volume (MODEL_CACHE; Windows bind mounts read slowly)
MODEL_DIR = local_copy(Path(os.environ.get("THAISLM_MODELS", "/app/models")), label="sign", log=logging.getLogger("sign-api").warning)
TTS_URL = os.environ.get("TTS_URL", "http://tts:8001")
TTS_URLS = [u.strip() for u in TTS_URL.split(",") if u.strip()]             # v10: GPU voice first, CPU voice as the fallback
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", 25 * 60))

app = FastAPI(title="ThaiSLM sign-api", version="10.0")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","), allow_methods=["*"], allow_headers=["*"])
_pipes: dict[tuple, SignPipeline] = {}
_lock = threading.Lock()


def pipe(vocab="conversation", llm=True) -> SignPipeline:
    key = (vocab, bool(llm))
    with _lock:
        if key not in _pipes:
            _pipes[key] = SignPipeline(MODEL_DIR, backend="onnx", device=os.environ.get("ORT_DEVICE", "auto"), vocab=vocab, use_llm=llm)
            logging.getLogger("sign-api").info("model_version=%s model_dir=%s backend=%s providers=%s", _pipes[key].cfg.get("version", "unknown"), MODEL_DIR, _pipes[key].be.name, getattr(_pipes[key].be, "providers", None))
        return _pipes[key]


FACE_FER_DIR = os.environ.get("THAISLM_FACE_FER", "")      # v11 face branch: expression from the face picture (models/face-model-*-v1), independent of the sign model
if FACE_FER_DIR and Path(FACE_FER_DIR).is_dir():
    FACE_FER_DIR = str(local_copy(Path(FACE_FER_DIR), label="face", log=logging.getLogger("sign-api").warning))
_face = None
_face_pool = None


def face_branch():
    """The face branch (modules/face_fer.py), loaded once; None when its folder is missing or broken — everything else keeps working."""
    global _face, _face_pool
    if _face is None:
        _face = False
        if FACE_FER_DIR and (Path(FACE_FER_DIR) / "config.json").exists():
            try:
                from modules.face_fer import FaceBranch
                _face = FaceBranch(FACE_FER_DIR, threads=int(os.environ.get("FACE_THREADS", "2")))
                _face_pool = _FacePool()                                            # the face work never runs on the sign thread
                logging.getLogger("sign-api").info("face_branch=%s providers=%s", _face.model.version, _face.model.sess.get_providers())
            except Exception as e:  # noqa: BLE001
                logging.getLogger("sign-api").error("face branch unavailable: %s", e)
    return _face or None


class _FacePool:
    """The face thread (2026-12-04): ONE worker (FaceBranch keeps per-call state), a priority queue instead of a FIFO.
    - a translate's face pass (prio 0) runs before waiting live overlay calls (prio 1): it no longer queues behind them;
    - a waiting call whose caller gave up is cancelled by the caller and skipped (live calls of several clients keep their FIFO order);
    - each future gets `started` (an Event set when it begins), so a caller can bound the QUEUE wait separately from the run.
    Same calls on the same inputs as before → the same answers; only the order of waiting work changes."""

    def __init__(self):
        import heapq, itertools, threading
        self._h, self._n, self._cv, self._heapq = [], itertools.count(), threading.Condition(), heapq
        threading.Thread(target=self._run, name="face", daemon=True).start()

    def submit(self, fn, *a, prio=0, **kw):
        from concurrent.futures import Future
        import threading
        fut = Future(); fut.started = threading.Event()
        fut.add_done_callback(lambda f: f.started.set())      # a cancelled call wakes its waiter at once
        with self._cv:
            self._heapq.heappush(self._h, (prio, next(self._n), fut, fn, a, kw))
            self._cv.notify()
        return fut

    def _run(self):
        while True:
            with self._cv:
                while not self._h:
                    self._cv.wait()
                _, _, fut, fn, a, kw = self._heapq.heappop(self._h)
            if not fut.set_running_or_notify_cancel():
                continue
            fut.started.set()
            try:
                fut.set_result(fn(*a, **kw))
            except BaseException as e:  # noqa: BLE001
                fut.set_exception(e)


FACE_RUN_S = float(os.environ.get("FACE_RUN_S", "4"))       # a live call that has STARTED is waited for this long (it is not stopped anyway)


def _face_call(fn, *a, timeout=float(os.environ.get("FACE_TIMEOUT_S", "3")), **kw):
    """Run a face-branch call on the face thread. timeout bounds the wait in the QUEUE; once the call runs, its answer is waited for (up to
    FACE_RUN_S). Before 2026-12-04 the deadline covered queue + run: a live call slower than 1.5 s (CPU shared with the browser's MediaPipe)
    was abandoned while still running, the next call queued behind it and missed its deadline too, and from then on EVERY overlay call
    failed while the face thread stayed 100 % busy on answers nobody read (and each translate's face pass waited behind them).
    Any failure / timeout = None (the caller answers `unknown`); never raises."""
    fb = face_branch()
    if fb is None or _face_pool is None:
        return None
    fut = None
    try:
        t0 = time.perf_counter()
        fut = _face_pool.submit(getattr(fb, fn), *a, prio=1 if fn == "live" else 0, **kw)
        if not fut.started.wait(timeout):
            raise TimeoutError("queued")
        # live overlay: a started call is waited for (its answer is the next label); other calls keep the old total deadline
        return fut.result(timeout=FACE_RUN_S if fn == "live" else max(0.0, timeout - (time.perf_counter() - t0)))
    except Exception as e:  # noqa: BLE001
        if fut is not None:
            fut.cancel()            # not started yet → never runs
        logging.getLogger("sign-api").warning("face branch %s failed or timed out: %s", fn, type(e).__name__ if not str(e) else e)
        return None


@app.on_event("startup")
def warm():
    try:
        fb = face_branch()
        if fb is not None:
            import numpy as np
            w = dict(t=0.0, g=np.full(2304, 128, np.uint8), side_px=80)
            if getattr(fb.model, "wants_96", False):         # ravhead-v1: the 96x96 AffectNet net too, else the first live call (1.5 s deadline) times out
                w["g96"] = np.full(9216, 128, np.uint8)
            fb.live([w])                                                                          # first-call latency
            # phase 4: also one full batch (16 distinct crops = the nets' chunk): the first LARGE batch ran ~3x slower per crop (202 vs 75 ms), so the
            # first live calls missed their 1.5 s deadline and queued up on the face thread (first translate after start: 11-36 s)
            rng = np.random.default_rng(0)
            fb.live([dict(t=0.2 * i, g=rng.integers(60, 200, 2304, dtype=np.uint8), side_px=80,
                          **({"g96": rng.integers(60, 200, 9216, dtype=np.uint8)} if "g96" in w else {})) for i in range(16)])
            # cold start (2026-12-03): the first sentences' face pass (prepare = every crop of the utterance in one call: the 48x48 net takes the
            # whole batch at once) still ran cold after ready — each new large batch size paid its start-up, the translate waited for it
            # (FACE_TIMEOUT_S) and the first live calls queued behind it and timed out. One utterance-sized pass per typical size here (distinct
            # crops: the crop cache would skip repeats). Same nets, same calls as a request; the results are thrown away.
            for n in (24, 48, 96):
                cr = [dict(t=0.1 * i, g=rng.integers(60, 200, 2304, dtype=np.uint8), side_px=80,
                           **({"g96": rng.integers(60, 200, 9216, dtype=np.uint8)} if "g96" in w else {})) for i in range(n)]
                fb.finish(fb.prepare(cr, 0.0), [dict(t0=0.0, t1=0.1 * n)])
    except Exception as e:  # noqa: BLE001
        print("face warm-up skipped:", e)
    p = pipe()
    import numpy as np
    from modules.parts import prep
    rng = np.random.RandomState(0)
    p.be.embed([prep(rng.uniform(0.3, 0.7, (30, 133, 2)).astype(np.float32), np.ones((30, 133), np.float32))])   # first-call latency
    # pitty: also one whole-utterance pass (encoder over 8 s → tagger → spotting): without it the FIRST real sentence paid ~10 s of
    # tagger + ~5 s of spotting start-up (measured 2026-10-24: 16.9 s vs 4.3 s for the same 8.8 s utterance). Never blocks start-up.
    try:
        T = 200
        kpi, sc, present = rng.uniform(0.3, 0.7, (T, 133, 2)).astype(np.float32), np.ones((T, 133), np.float32), np.ones(T, bool)
        prob, H = p._tag(kpi, sc, present)
        p._spot(kpi, sc, prob, present, H)
        # cold start (2026-12-03): random frames give no sign segment, so the reading stages (span head over segments, hand descriptors,
        # landmark encoder, calibration, letter spelling) still ran for the first time on the user's first signs (spotting 0.6-0.9 s vs
        # 0.2-0.35 s warm). A tagger pattern with sign-like onsets makes back() produce segments, at three utterance lengths. Results unused.
        for T in (200, 120, 300):
            kpi, sc, present = rng.uniform(0.3, 0.7, (T, 133, 2)).astype(np.float32), np.ones((T, 133), np.float32), np.ones(T, bool)
            _, H = p._tag(kpi, sc, present)
            fake = np.tile(np.float32([0.9, 0.05, 0.05]), (T, 1))
            for a in range(10, T - 30, 45):
                fake[a] = [0.02, 0.9, 0.08]; fake[a + 1:a + 28] = [0.02, 0.08, 0.9]
            segs, _, _ = p.back(dict(kpi=kpi, sc=sc, present=present, prob=fake, H=H, f=1.0))
            segs = p._spell(kpi, sc, H, segs, p.spot_all.get("alphabet", "en") if p.spot_all.get("alphabet", "off") != "off" else "en")
            if p.span is not None and segs:
                p.span(H, [(s["f0"], max(s["f1"], s["f0"] + 1)) for s in segs])
    except Exception as e:  # noqa: BLE001
        print("warm-up (utterance) skipped:", e)


class Frame(BaseModel):
    t: float = Field(..., description="timestamp in ms")
    pose: list[list[float]] = []
    lh: list[list[float]] = []
    rh: list[list[float]] = []
    face: list[list[float]] = []
    bs: list[float] = []
    fl: list[int] = Field([], description="phase 4: [left, right] = 1 when that hand came from the browser's full-frame hand fill (not Holistic)")


class FaceCrop(BaseModel):
    t: float = Field(..., description="timestamp in ms, same clock as the frames of the request")
    g: str = Field(..., description="base64 of the 48x48 uint8 grayscale face crop (2304 bytes)")
    g96: str | None = Field(None, description="base64 of the 96x96 uint8 grayscale crop of the same box (9216 bytes); sent when /v1/face/info says wants_96")
    side: float | None = Field(None, description="face size in the camera picture, px")
    occ: float = Field(0.0, ge=0, le=1, description="share of a hand's points inside the face box")
    pts: list[float] | None = Field(None, description="the 68 face points in camera pixels, x0,y0,x1,y1,… (136 numbers): the brow-furrow cue")


def _crops(items):
    out = []
    for c in items[:MAX_FRAMES]:
        try:
            b = base64.b64decode(c.g)
            if len(b) == 2304:
                out.append(dict(t=c.t / 1000.0, g=b, side_px=c.side, occluded=c.occ))
                if c.g96:
                    b96 = base64.b64decode(c.g96)
                    if len(b96) == 9216:
                        out[-1]["g96"] = b96
                if c.pts and len(c.pts) == 136:
                    out[-1]["pts"] = c.pts
        except Exception:  # noqa: BLE001
            continue
    return out


class MySign(BaseModel):
    word: str
    z: str = Field(..., description="base64 float16 embedding [768] as returned in a segment's `emb`")


def _b64_to_vec(z: str):
    import numpy as np
    try:
        v = np.frombuffer(base64.b64decode(z), np.float16).astype(np.float32)
        return v if v.shape == (768,) else None
    except Exception:  # noqa: BLE001
        return None


def _vec_to_b64(v) -> str:
    import numpy as np
    return base64.b64encode(np.asarray(v, np.float16).tobytes()).decode()


class TranslateRequest(BaseModel):
    frames: list[Frame]
    width: int
    height: int
    vocab: str = "conversation"
    llm: bool = True
    speak: bool = False
    speak_min_p: float = Field(0.8, ge=0, le=1)  # speech follows the web's word filter: words with P(correct) ≥ this (accepted ones always) are said, the rest is a pause "…"
    voice: str = "male"                         # male | female (speech v3 voice profile)
    face_question: bool = False                 # experimental: furrowed brows at the end → yes/no question (ไหม)
    face_baseline: list[float] | None = None    # the signer's resting-face blendshapes (52), measured by the client
    user_bank: list[MySign] = []                # this user's confirmed signs (personal sign memory, kept by the client)
    alphabet: str = "en"                        # fingerspelled letters: en (A–Z) | th (ก–ฮ, vowels) | both | off
    spell_only: bool = False                    # this utterance is fingerspelling only (the "สะกดอย่างเดียว" button)
    face_crops: list[FaceCrop] = []             # v11 face branch: 48x48 gray face pictures cut by the client (late fusion only: the sign path never reads them)
    perf_mode: str | None = None                 # optional client live-capture diagnostic mode
    face_every: int | None = Field(default=None, ge=1)  # optional requested expression cadence
    client_fps: float | None = None              # optional FPS measured from captured frame timestamps


def _spoken_text(out, min_p):
    """What the screen shows for this result at filter `min_p` (web/lib/shown.ts shownText): the words that pass the filter, "…" for the
    signs below it — or the sentence when every sign is accepted. Returns (text, tentative)."""
    signs = [s for s in out.get("segments", []) if s["status"] != "transition"]
    shows = lambda s: s["status"] == "accepted" or (s.get("p") or 0) >= min_p      # noqa: E731
    if any(s["status"] != "accepted" and shows(s) for s in signs):
        return re.sub(r"(…\s*){2,}", "… ", " ".join(s["word"] if shows(s) else "…" for s in signs)).strip(), True      # neighbouring unread signs = one pause
    sent = out.get("sentence") or ""
    return sent or (out.get("language") or {}).get("tentative_sentence_th") or "", not sent


FER_TO_SPEECH = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry", "fear": "fear", "fearful": "fear", "disgust": "disgust",
                 "disgusted": "disgust", "surprise": "surprise", "surprised": "surprise"}        # the face model's labels -> the voice's 7 FER2013 emotions
TTS_DEFER = os.environ.get("TTS_DEFER", "1") != "0"        # 1 (default): the result returns without waiting for the voice; the web fetches the audio (speak_text) itself


def _voice_affect(out):
    """(emotion, intensity) for the voice from the face model's affect: only a confident non-neutral emotion is voiced, and subtly (0.25-0.75)."""
    fer = out.get("face_fer") or {}
    if fer.get("ok") and (fer.get("summary") or {}).get("valid_frac", 0) >= 0.25:       # v11: late fusion of the face picture's expression with the v9 affect
        from modules.face_fer import speech_affect
        emo, inten, _ = speech_affect(fer["summary"], (out.get("face") or {}).get("affect"), grammar=out.get("face"))
        return emo, inten
    aff = (out.get("face") or {}).get("affect") or {}
    emo = FER_TO_SPEECH.get(str(aff.get("emotion") or (out.get("face") or {}).get("emotion") or "").lower(), "neutral")
    conf = aff.get("confidence")
    if emo == "neutral" or (conf is not None and conf < 0.5):
        return None, None
    inten = aff.get("intensity") if aff.get("intensity") is not None else (out.get("face") or {}).get("intensity")
    return emo, round(0.25 + 0.5 * min(max(float(inten if inten is not None else 0.5), 0.0), 1.0), 2)


def _speak(text, voice="male", emotion=None, intensity=None):
    """Speech v4: the text (with "…" where a sign is unread) → the tts service → base64 WAV; None when nothing is sayable or the service is down
    (speech is optional; the text is the result)."""
    body = dict(text=text, voice=voice)
    if emotion:
        body.update(emotion=emotion, intensity=intensity if intensity is not None else 0.5)
    for url in TTS_URLS:
        try:
            r = httpx.post(f"{url}/v1/speak", json=body, timeout=60)
            if r.status_code == 400:
                return None                                   # only gaps: nothing to say
            r.raise_for_status()
            return base64.b64encode(r.content).decode()
        except Exception:  # noqa: BLE001
            continue
    return None


def _attach_speech(out, min_p, voice, say):
    text, tentative = _spoken_text(out, min_p)
    if text.replace("[?]", "").replace("…", "").strip():
        emo, inten = _voice_affect(out)
        out["spoken"] = "tentative" if tentative else "sentence"
        out["speak_text"], out["speak_emotion"], out["speak_intensity"] = text, emo, inten
        if not TTS_DEFER:
            say("tts", 0.9)
            out["audio_wav_b64"] = _speak(text, voice, emo, inten)


def _public(result):
    keep = ("title", "duration_s", "n_frames", "signer_visible_frac", "signing_frac", "mirrored_to_right_hand", "sentence", "vocab", "model", "model_version", "timings_ms")
    out = {k: result.get(k) for k in keep}
    if result.get("hand_canonicalization") is not None:
        out["hand_canonicalization"] = result["hand_canonicalization"]
    out["segments"] = [dict(t0=s["t0"], t1=s["t1"], status=s["status"], word=s["nearest"], p=round(s.get("p_correct", 0), 3), kind=s.get("kind", "sign"),
                            candidates=[c["word"] for c in s["candidates"][:5]],     # words only: the web shows them in the [?] menu
                            candidate_scores=[dict(word=c["word"], score=c.get("score"), ai_prob=c.get("ai_prob"), pose_score=c.get("pose_score"), fused_score=c.get("fused_score")) for c in s["candidates"][:5]],
                            **({"symbolic": s["symbolic"]} if "symbolic" in s else {}),
                            # v11 (additive; absent for v10): three-way decision KNOWN-SURE / KNOWN-AMBIGUOUS / UNKNOWN + its alternatives
                            **({"decision": s["decision"], "alternatives": s.get("alternatives", []), "p_known": s.get("p_known")} if "decision" in s else {}),
                            **({"hand_frac": s["hand_frac"]} if "hand_frac" in s else {}),
                            # the personal sign memory learns from this embedding: never from a sign nobody saw the hands of (it would teach "ฉัน" / "กิน" for a hand-less wrist)
                            **({"emb": _vec_to_b64(s["emb"])} if "emb" in s and s.get("hand_frac", 1.0) >= 0.5 else {}))
                       for s in result.get("segments", [])]
    f = result.get("fusion") or {}
    out["language"] = {k: f.get(k) for k in ("sentence_th", "tentative_sentence_th", "meaning_th", "evidence_gloss", "evidence_guard", "provider", "chosen")}
    face = result.get("face") or {}
    out["face"] = {k: face.get(k) for k in ("question_yesno", "question_furrow", "question_wh", "negation", "affirmation", "emotion", "emotion_th", "intensity",
                                            "face_frames")}
    out["face"]["brow_furrow_rel"] = (face.get("cues") or {}).get("brow_furrow_rel")
    aff = face.get("affect")                   # v9 face model (models/face-model): fused affect + Thai explanation
    if aff:
        out["face"]["affect"] = {k: aff.get(k) for k in ("emotion", "emotion_th", "probs", "valence", "arousal", "intensity", "confidence",
                                                          "explanation_th", "sources")}
    return out


class FaceRequest(BaseModel):
    crops: list[FaceCrop] = []
    state: dict | None = None                    # the smoother state returned by the previous call (the service itself keeps none)


@app.post("/v1/face")
def face_live(req: FaceRequest):
    """Live expression label for the camera overlay: new face crops (+ the previous state) → the smoothed expression and the new state.
    Independent of the sign endpoints; any failure answers `unknown` (200) so the overlay degrades, never the sign path."""
    if len(req.crops) > 64:
        raise HTTPException(413, "too many crops")
    crops = _crops(req.crops)
    res = _face_call("live", crops, req.state, timeout=1.5)
    if res is None:
        return dict(ok=False, error="face branch unavailable", frames=[], smoothed=dict(expression="unknown", confidence=0.0, probs=None, valid=False), state=req.state)
    if FACE_DEBUG_DIR and crops:
        _face_debug(crops, res)
    return res


FACE_DEBUG_DIR = os.environ.get("FACE_DEBUG_DIR", "")      # diagnosis only: save each live call's face crops + the model's probabilities (off when empty)


def _face_debug(crops, res):
    """Save one /v1/face call (crops, per-frame probabilities, what was shown) to FACE_DEBUG_DIR as .npz. Never raises."""
    try:
        import numpy as np
        fb = face_branch()
        t, G, Q, G96 = fb._frames(crops)
        P = fb.model.probs(G, G96)
        d = Path(FACE_DEBUG_DIR); d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"face_{time.time():.3f}.npz", t=t, g=G, q=Q, has96=np.array([h is not None for h in G96]),
                            g96=np.stack([h if h is not None else np.zeros((96, 96), np.uint8) for h in G96]), probs=P,
                            side=np.array([c.get("side_px") or 0 for c in crops], np.float32), occ=np.array([c.get("occluded", 0.0) for c in crops], np.float32),
                            frames=np.array([f["expression"] for f in res.get("frames", [])]), shown=str(res.get("smoothed", {}).get("expression")),
                            pts=np.array([c["pts"] if c.get("pts") else [np.nan] * 136 for c in crops], np.float32))
    except Exception as e:  # noqa: BLE001
        logging.getLogger("sign-api").warning("face debug dump failed: %s", e)


@app.get("/v1/face/info")
def face_info():
    fb = face_branch()
    if fb is None:
        return dict(ok=False)
    c = fb.model.cfg
    return dict(ok=True, name=fb.model.version, classes=fb.model.classes, crop=c.get("crop"), unknown=fb.model.unk, smoother=fb.sm_cfg, input=c.get("input"),
                wants_96=bool(getattr(fb.model, "wants_96", False)), wants_pts=bool(getattr(fb, "brow", None)), providers=fb.model.sess.get_providers())


@app.get("/health/live")
@app.get("/health/ready")
def health_probe():
    """sign-api loads + warms everything inside the server's start-up (the port opens only when it is done; the gateway answers an explained
    503 "starting" until then), so a process that answers is a ready one."""
    return dict(ok=True, loaded=[f"{k[0]}{'+llm' if k[1] else ''}" for k in _pipes])


@app.get("/v1/health")
def health():
    return dict(ok=True, models=str(MODEL_DIR), loaded=[f"{k[0]}{'+llm' if k[1] else ''}" for k in _pipes], face=(face_branch().model.version if face_branch() else None))


@app.get("/v1/info")
def info():
    cfg = read_json(MODEL_DIR / "config.json")
    p = pipe()
    return dict(version=cfg.get("version"), built=cfg.get("built"), concepts_full=len(p.concepts), bank_clips=int(len(p.bank.c)),
                conversation_concepts=int(len(p.bank.concepts_present)), llm=bool(os.environ.get("OPENAI_API_KEY")), extractor="MediaPipe Holistic 1.0.1", live=cfg.get("live"))   # v12: live-mode rules shipped by the model (null = v10 rules)


# ----------------------------------------------------------------------------- v12 prompted live capture (prompt-opt-v12 §1I)
# The page /sign/live?script=<name> shows prompts and uploads the CONTINUOUS landmark stream of the session (landmarks only, never video)
# in chunks → cache/live_labeled/<session>/part_<seq>.json.gz. Read-only for the model: nothing here changes recognition.
_REPO = next((q for q in Path(__file__).resolve().parents if (q / "artifacts").is_dir()), Path(__file__).resolve().parent)   # repo checkout or /app
_CAPTURE_DIR = Path(os.environ.get("THAISLM_CAPTURE_DIR") or (_REPO / "cache" / "live_labeled"))      # docker: /app/live_labeled (mounted)
_SCRIPT_DIR = Path(os.environ.get("THAISLM_SCRIPT_DIR") or (_REPO / "artifacts" / "eval" / "live_scripts"))   # docker: /app/live_scripts (mounted)
_SAFE = re.compile(r"^[A-Za-z0-9_\-]{1,80}$")


@app.get("/v1/capture/script/{name}")
def capture_script(name: str):
    if not _SAFE.match(name):
        raise HTTPException(400, "bad script name")
    f = _SCRIPT_DIR / f"{name}.json"
    if not f.exists():
        raise HTTPException(404, f"no script {name} (python main.py live-capture script --name {name})")
    return json.loads(f.read_text(encoding="utf-8"))


@app.post("/v1/capture/chunk")
def capture_chunk(body: dict):
    import gzip
    sess, seq = str(body.get("session", "")), int(body.get("seq", -1))
    if not _SAFE.match(sess) or seq < 0:
        raise HTTPException(400, "bad session / seq")
    d = _CAPTURE_DIR / sess
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / f"part_{seq:05d}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(body, f, ensure_ascii=False)
    return dict(ok=True, session=sess, seq=seq, frames=len(body.get("frames") or []))


@app.get("/v1/vocab")
def vocab():
    return read_json(MODEL_DIR / "vocab_conversation.json")


def _start_face_fer(crops):
    """Phase 4: the face nets over the utterance's crops start on the face thread BEFORE the sign pipeline runs (they do not need the sign
    result; measured in the real browser: 0.7-2.9 s that used to come after the sign work). → a future of FaceBranch.prepare, or None."""
    fb = face_branch()
    if not crops or fb is None or _face_pool is None:
        return None
    try:
        return _face_pool.submit(fb.prepare, crops, 0.0, prio=0)
    except Exception:  # noqa: BLE001
        return None


def _attach_face_fer(out, crops, started=None):
    """Late fusion: the face branch's expression track / per-sign summary go under their own key `face_fer`. Nothing the sign pipeline
    produced (segments, sentence, language, face cues) is read for anything but the segment times, and nothing of it is changed.
    started = _start_face_fer(crops) (the nets already running): wait for it with the same deadline as before, counted from now."""
    if not crops or face_branch() is None:
        return
    segs = [dict(t0=s["t0"], t1=s["t1"]) for s in out.get("segments", [])]
    if started is not None:
        try:
            res = face_branch().finish(started.result(timeout=float(os.environ.get("FACE_TIMEOUT_S", "3"))), segs)
        except Exception as e:  # noqa: BLE001  (timeout / failure = no face_fer key, exactly as _face_call)
            started.cancel()                                # not started yet → never runs (it would only delay the next calls)
            logging.getLogger("sign-api").warning("face branch process failed or timed out: %s", type(e).__name__ if not str(e) else e)
            res = None
    else:
        res = _face_call("process", crops, segs, 0.0)
    if res is not None:
        res["track"] = res.get("track", [])[:240]
        out["face_fer"] = res


STAGE_P = dict(schema=0.05, tagger=0.15, spotting=0.45, face=0.7, language=0.8)


def _check(req: TranslateRequest):
    if not req.frames:
        raise HTTPException(400, "no frames")
    if len(req.frames) > MAX_FRAMES:
        raise HTTPException(413, f"too many frames (max {MAX_FRAMES})")
    if req.vocab not in ("conversation", "full"):
        raise HTTPException(400, "vocab must be conversation | full")


SAVE_DIR = os.environ.get("THAISLM_SAVE_REQUESTS", "")      # diagnosis: keep each utterance's landmarks + result (landmarks only, no video)


_SAVE_POOL = None


def _save_request(req: TranslateRequest, out: dict, hand_canonicalization: dict | None, hand_gap_s: float):
    """Diagnosis copy of the utterance, written on a background thread (phase 4): the dump + gzip of a ~2 MB request took ~0.1-0.4 s and
    ran before the answer went back. Same file, same content; the result is final when it is queued (the response only reads it)."""
    global _SAVE_POOL
    if not SAVE_DIR:
        return
    if _SAVE_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _SAVE_POOL = ThreadPoolExecutor(1, thread_name_prefix="save")
    _SAVE_POOL.submit(save_request, SAVE_DIR, req, out, hand_canonicalization, hand_gap_s)


_ACTIVE = [0]                       # whole-utterance requests being computed right now: live-stream steps wait for them (same answer, less CPU contention)
_ACTIVE_LOCK = threading.Lock()


def _busy():
    return _ACTIVE[0] > 0


def _frames_job(req: TranslateRequest, progress=None):
    with _ACTIVE_LOCK:
        _ACTIVE[0] += 1
    try:
        return _frames_job_inner(req, progress)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE[0] -= 1


def _frames_job_inner(req: TranslateRequest, progress=None):
    t = time.perf_counter()
    say = progress or (lambda stage, p: None)
    p = pipe(req.vocab, req.llm)
    raw = p.landmarks_from_browser([f.__dict__ for f in req.frames], (req.height, req.width))     # the validated fields as they are (from_browser only reads them; model_dump copied every list: ~20-90 ms)
    crops = _crops(req.face_crops)
    face_job = _start_face_fer(crops)                     # runs next to the sign pipeline (independent inputs)
    ub = [(m.word, v) for m in req.user_bank[:600] if (v := _b64_to_vec(m.z)) is not None]
    r = p.run_landmarks(raw, title="camera", progress=lambda st, f: say(st, STAGE_P.get(st, f)), face_question=req.face_question,
                        face_baseline=req.face_baseline, user_bank=ub, alphabet=req.alphabet if req.alphabet in ("en", "th", "both", "off") else "off",
                        spell_only=req.spell_only)
    out = _public(r)
    _attach_face_fer(out, crops, face_job)              # the sign result is final here; the face branch only adds its own key
    if req.speak:
        _attach_speech(out, req.speak_min_p, req.voice, say)
    out["timings_ms"]["total_ms"] = round((time.perf_counter() - t) * 1000, 1)
    _save_request(req, out, r.get("hand_canonicalization"), float(p.spot_all.get("hand_gap_s", 0.2)))
    return out


def _video_job(path, name, vocab, llm, speak, face_question, progress=None, speak_min_p=0.8, voice="male", alphabet="en", spell_only=False):
    t = time.perf_counter()
    say = progress or (lambda stage, p: None)
    p = pipe(vocab, llm)
    prog = lambda st, f: say(st, 0.6 * f if st == "mediapipe" else 0.6 + 0.4 * STAGE_P.get(st, f))      # noqa: E731
    t_mp = time.perf_counter()
    raw = p.landmarks_from_video(path, progress=lambda f: prog("mediapipe", f))        # exactly what p.run() does first; kept so the face branch can reuse the face points
    if raw is None:
        raise HTTPException(422, "no frames decoded")
    mp_ms = (time.perf_counter() - t_mp) * 1000
    r = p.run(path, raw=raw, face_question=face_question, alphabet=alphabet if alphabet in ("en", "th", "both", "off") else "off", spell_only=spell_only,
              progress=prog)
    if r.get("error"):
        raise HTTPException(422, r["error"])
    r["timings_ms"]["mediapipe_ms"] = round(mp_ms, 1)
    r["title"] = name
    out = _public(r)
    if face_branch() is not None:                       # the face pictures come from the same video at the face points MediaPipe found (read only)
        try:
            from modules.face_fer import crops_from_video
            _attach_face_fer(out, crops_from_video(path, raw, with96=bool(getattr(face_branch().model, "wants_96", False)), **(face_branch().model.cfg.get("crop") or {})))
        except Exception as e:  # noqa: BLE001
            logging.getLogger("sign-api").warning("face crops from video failed: %s", e)
    if speak:
        _attach_speech(out, speak_min_p, voice, say)
    out["timings_ms"]["total_ms"] = round((time.perf_counter() - t) * 1000, 1)
    return out


def _stream(job):
    """Run job(progress) in a worker thread; stream progress lines and the result as NDJSON (one JSON object per line)."""
    q: queue.Queue = queue.Queue()

    def work():
        try:
            q.put(dict(result=job(lambda stage, p: q.put(dict(stage=stage, p=round(float(p), 3))))))
        except HTTPException as e:
            q.put(dict(error=str(e.detail), status=e.status_code))
        except Exception as e:  # noqa: BLE001
            q.put(dict(error=f"{type(e).__name__}: {e}", status=500))
        q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def gen():
        yield json.dumps(dict(stage="received", p=0.02)) + "\n"
        while (m := q.get()) is not None:
            yield json.dumps(m, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


def _save_upload(file: UploadFile):
    suffix = Path(file.filename or "v.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
        return tmp.name


async def _translate_body(request: Request) -> TranslateRequest:
    """The request body → TranslateRequest with pydantic's JSON parser (one pass in Rust: ~35 ms for a 10 s, 2 MB utterance instead of
    ~100-150 ms for FastAPI's json.loads + Python-mode validation). Same fields, same validation rules, same float values; errors → 422."""
    from pydantic import ValidationError
    body = await request.body()
    if request.headers.get("content-encoding", "").strip().lower() == "gzip":     # mobile v2: the phone gzips its landmark JSON (lossless)
        import zlib
        try:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            body = d.decompress(body, 200 << 20)
            if d.unconsumed_tail:
                raise HTTPException(413, "body too large")
        except (zlib.error, OSError, EOFError):
            raise HTTPException(400, "bad gzip body")
    try:
        return TranslateRequest.model_validate_json(body)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False))


@app.post("/v1/translate")
def translate(req: TranslateRequest = Depends(_translate_body)):
    _check(req)
    return _frames_job(req)


@app.post("/v1/translate/stream")
def translate_stream(req: TranslateRequest = Depends(_translate_body)):
    _check(req)
    return _stream(lambda progress: _frames_job(req, progress))


@app.post("/v1/translate/video")
def translate_video(file: UploadFile = File(...), vocab: str = Query("conversation"), llm: bool = Query(True), speak: bool = Query(False),
                    face_question: bool = Query(False), speak_min_p: float = Query(0.8, ge=0, le=1), voice: str = Query("male"), alphabet: str = Query("en"),
                    spell_only: bool = Query(False)):
    path = _save_upload(file)
    try:
        return _video_job(path, file.filename, vocab, llm, speak, face_question, speak_min_p=speak_min_p, voice=voice, alphabet=alphabet,
                          spell_only=spell_only)
    finally:
        os.unlink(path)


@app.post("/v1/translate/video/stream")
def translate_video_stream(file: UploadFile = File(...), vocab: str = Query("conversation"), llm: bool = Query(True), speak: bool = Query(False),
                           face_question: bool = Query(False), speak_min_p: float = Query(0.8, ge=0, le=1), voice: str = Query("male"), alphabet: str = Query("en"),
                           spell_only: bool = Query(False)):
    path = _save_upload(file)

    def job(progress):
        try:
            return _video_job(path, file.filename, vocab, llm, speak, face_question, progress, speak_min_p, voice, alphabet, spell_only)
        finally:
            os.unlink(path)
    return _stream(job)


@app.websocket("/v1/live")
async def live(ws: WebSocket):
    """v10 streaming recognition (modules/stream.LiveStream): words appear while the person signs instead of after the hands go down.
    The model work runs on the stream's own thread; this coroutine only forwards frames and sends changes."""
    import asyncio
    import numpy as np
    from modules.mediapipe_pose import from_browser
    from modules.stream import KEYS, LiveStream
    await ws.accept()
    init = await ws.receive_json()
    hw = tuple(int(x) for x in init.get("hw") or (init.get("height", 720), init.get("width", 1280)))
    p = pipe(init.get("vocab", "conversation"), llm=False)
    cfg = {**dict(step_s=0.5, lookahead_s=0.8, stable_n=1), **(p.spot_all.get("stream") or {})}     # the model's "stream" overrides v9's
    stream = LiveStream(p, hw, alphabet=init.get("alphabet", p.spot_all.get("alphabet", "en")), defer=_busy, **cfg)
    sent, last = 0, None

    def changes(final=False):
        nonlocal sent, last
        conf, part = stream.confirmed, [dict(word=x["word"], status=x["status"], p=x["p"]) for x in stream.partial_segments]
        if len(conf) == sent and part == last and not final:
            return None
        new = [dict(word=c["word"], status=c["status"], t0=round(c["t0"], 2), t1=round(c["t1"], 2), latency=round(c["latency"], 2),
                    p=round(float(c["p"]), 3))
               for c in conf[sent:]]
        sent, last = len(conf), part
        return dict(partial=[] if final else part, confirmed=new, final=final)
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("end"):
                break
            if "pause" in msg:                    # phase 3: the client sent the whole utterance early → stop stepping (frames keep buffering)
                stream.paused = bool(msg["pause"])
                continue
            if msg.get("fl"):                     # the live preview reads Holistic's hands only (as before the fill); the whole-utterance request gets the fill
                msg = {**msg, **{k: [] for k, f in zip(("lh", "rh"), msg["fl"]) if f}}
            raw = from_browser([msg], hw)
            stream.add({k: raw[k][0] for k in KEYS}, float(msg.get("t", 0.0)) / 1000.0)
            ch = changes()
            if ch:
                await ws.send_json(ch)
        await asyncio.get_running_loop().run_in_executor(None, lambda: stream.close(flush=not (_busy() or stream.paused)))      # a request for the whole utterance is already running / was sent: it gives the final words
        await ws.send_json(changes(final=True))
        await ws.close()
    except WebSocketDisconnect:
        stream.close(flush=False)
