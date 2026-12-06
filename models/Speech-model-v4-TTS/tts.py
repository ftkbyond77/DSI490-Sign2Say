"""Inference for a ThonburianTTS (F5-TTS) model dir: voice profiles, gap marker, 7 FER2013 emotions with intensity, low latency.

    from tts import Speech
    s = Speech("models/Speech-model-v4-TTS")                       # model.safetensors, vocab.txt, voices.json, refs/*.wav, config.json
    wav, sr = s.say("ฉันชอบแมว", voice="male")                       # no expression -> neutral
    wav, sr = s.say("ฉันชอบแมว", emotion="happy", intensity=0.5)     # intensity 0..1 (0 == neutral), up to 1.5 allowed
    wav, sr = s.say([("ดีใจจัง", "happy"), ("แล้วไงต่อ", "surprise")]) # pieces -> one waveform
    wav, sr = s.say("ฉัน … แม่")                                     # "…" / "___" / "[?]" -> natural pause or soft hum
    s.save("out.wav", wav, sr)

Voice = reference-audio prompt (voices.json). Emotion = one tag symbol in front of the text (config.json "emotion_tags"; an unused vocab symbol, so
the checkpoint stays loadable); intensity interpolates the tag's embedding between the neutral tag and the emotion tag.
"""
import json, re, time
from pathlib import Path

import numpy as np, soundfile as sf, torch

ARCH = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)   # same as the baseline loader
GAP = "…"
EMOTIONS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
ALIASES = {"curious": ("surprise", 0.4), "fearful": ("fear", 1.0), "disgusted": ("disgust", 1.0), "surprised": ("surprise", 1.0), "joy": ("happy", 1.0)}
# emotion -> (shift of mean F0 in semitones, F0-range scale, speaking-rate factor, gain dB) at strength 1.0: the same descriptive templates (after Banse & Scherer 1996)
# the model's tags were trained with; the strength s scales every deviation linearly
TEMPLATE = {"happy": (1.5, 1.30, 1.06, 2.0), "sad": (-1.5, 0.60, 0.85, -3.0), "angry": (1.0, 1.35, 1.08, 4.0),
            "fear": (3.0, 1.10, 1.12, -1.0), "disgust": (-1.0, 0.90, 0.90, -1.0), "surprise": (3.5, 1.50, 1.00, 2.0)}
_TH = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def normalize(text: str) -> str:
    """Same text policy as training: Thai digits -> Arabic, every 'unreadable' marker -> one '…', tidy spaces."""
    t = (text or "").translate(_TH)
    t = re.sub(r"\[\?\]|_{2,}|\.{2,}|…+|\*{2,}", GAP, t)
    t = re.sub(r"(?:\s*…\s*){2,}", f" {GAP} ", t)                  # neighbouring unread signs = ONE gap
    t = re.sub(r"\s*…\s*", f" {GAP} ", t)
    return re.sub(r"\s+", " ", t).strip()


def emotionize(y, emo, s, sr=24000):
    """Praat PSOLA: move the clip's own F0 mean/range, rate and level toward `emo` by strength s (0..1). Returns y unchanged when Praat is missing or the clip has too few pitch points."""
    try:
        import parselmouth
        from parselmouth.praat import call
    except ImportError:
        return y
    st, rg, rate, db = TEMPLATE[emo]
    snd = parselmouth.Sound(np.asarray(y, np.float64), sr)
    man = call(snd, "To Manipulation", 0.01, 70, 450)
    pt = call(man, "Extract pitch tier"); n = call(pt, "Get number of points")
    if n < 3:
        return y
    t = np.array([call(pt, "Get time from index", i) for i in range(1, n + 1)]); f = np.array([call(pt, "Get value at index", i) for i in range(1, n + 1)])
    med = np.median(f); f2 = med * 2 ** (s * st / 12) * (f / med) ** (1 + s * (rg - 1))
    new = call("Create PitchTier", "p", 0, snd.xmax)
    for a_, b_ in zip(t, f2):
        call(new, "Add point", float(a_), float(b_))
    call([new, man], "Replace pitch tier")
    dur = call("Create DurationTier", "d", 0, snd.xmax); r = 1 / (1 + s * (rate - 1))
    call(dur, "Add point", 0.0, r); call(dur, "Add point", snd.xmax, r)
    call([dur, man], "Replace duration tier")
    out = call(man, "Get resynthesis (overlap-add)").values[0].astype(np.float32) * 10 ** (s * db / 20)
    pk = float(np.max(np.abs(out))) if len(out) else 0.0
    return (out * (0.95 / pk)).astype(np.float32) if pk > 0.95 else out   # scale down instead of hard-clip (was np.clip: audible crackle on happy/angry)


def _f5():
    """f5_tts's loaders without its heavy package imports (phase 4 · latency opt2). `import f5_tts.infer.utils_infer` also imports the
    training stack (f5_tts.model → Trainer → wandb / datasets / matplotlib) and transformers.pipeline (→ torchvision / torch._dynamo):
    ~20 s of the tts container's start, none of it used here. This loads only the modules inference needs (DiT, CFM, utils) and uses
    copies of utils_infer's load_checkpoint / load_model / preprocess_ref_audio_text (same code, f5-tts 1.1.22) — the same weights, dtype
    and reference audio. Any problem (another f5-tts version …) → the original utils_infer functions. F5_LEAN=0 = always the original."""
    import os, sys, types, importlib, importlib.util
    if os.environ.get("F5_LEAN", "1") != "0":
        try:
            if "librosa.filters" not in sys.modules:
                # f5_tts.model.modules imports librosa.filters.mel at the top, but calls it only for the BigVGAN mel (this model: Vocos);
                # librosa.filters pulls scipy.signal (~5 s). A proxy that loads the real module on first use of anything in it.
                def _real():
                    if getattr(sys.modules.get("librosa.filters"), "_thaislm_lazy", False):
                        del sys.modules["librosa.filters"]
                    return importlib.import_module("librosa.filters")
                lz = types.ModuleType("librosa.filters")
                lz._thaislm_lazy = True
                lz.mel = lambda *a, **k: _real().mel(*a, **k)
                lz.__getattr__ = lambda name: getattr(_real(), name)
                sys.modules["librosa.filters"] = lz
            if "f5_tts.model" not in sys.modules:
                spec = importlib.util.find_spec("f5_tts.model")
                pkg = types.ModuleType("f5_tts.model")
                pkg.__path__, pkg.__spec__, pkg.__file__ = list(spec.submodule_search_locations), spec, spec.origin
                sys.modules["f5_tts.model"] = pkg                  # the package without its __init__ (which imports the Trainer)
            from f5_tts.model.backbones.dit import DiT
            from f5_tts.model.cfm import CFM
            from f5_tts.model.utils import get_tokenizer
            m = sys.modules["f5_tts.model"]
            if not hasattr(m, "DiT"):
                m.DiT, m.CFM = DiT, CFM
            return types.SimpleNamespace(DiT=DiT, CFM=CFM, get_tokenizer=get_tokenizer, load_model=_lean_load_model,
                                         load_vocoder=_lean_load_vocoder, preprocess_ref_audio_text=_lean_preprocess_ref, lean=True)
        except Exception as e:  # noqa: BLE001
            print(f"tts: lean f5 import failed ({type(e).__name__}: {e}) — full f5_tts import")
            for k in [k for k in sys.modules if k == "f5_tts.model" or k.startswith("f5_tts.model.")]:
                del sys.modules[k]
    from f5_tts.infer.utils_infer import load_model, load_vocoder, preprocess_ref_audio_text
    from f5_tts.model import DiT, CFM
    import types
    return types.SimpleNamespace(DiT=DiT, CFM=CFM, load_model=load_model, load_vocoder=load_vocoder, preprocess_ref_audio_text=preprocess_ref_audio_text, lean=False)


def _lean_load_vocoder(vocoder_name="vocos", device="cpu"):
    """utils_infer.load_vocoder('vocos') from the local Hugging Face cache (baked into the image) — no Hub request at start; the Hub only
    when the files are not cached."""
    from huggingface_hub import hf_hub_download
    from vocos import Vocos
    repo = "charactr/vocos-mel-24khz"
    try:
        cfg, mdl = (hf_hub_download(repo_id=repo, filename=f, local_files_only=True) for f in ("config.yaml", "pytorch_model.bin"))
    except Exception:  # noqa: BLE001
        cfg, mdl = (hf_hub_download(repo_id=repo, filename=f) for f in ("config.yaml", "pytorch_model.bin"))
    vocoder = Vocos.from_hparams(cfg)
    vocoder.load_state_dict(torch.load(mdl, map_location="cpu", weights_only=True))
    return vocoder.eval().to(device)


def _lean_load_model(model_cls, model_cfg, ckpt_path, mel_spec_type="vocos", vocab_file="", ode_method="euler", use_ema=True, device="cpu"):
    """= utils_infer.load_model + load_checkpoint (f5-tts 1.1.22) for a .safetensors EMA checkpoint."""
    from f5_tts.model.cfm import CFM
    from f5_tts.model.utils import get_tokenizer
    from safetensors.torch import load_file
    vocab_char_map, vocab_size = get_tokenizer(vocab_file, "custom")
    dtype = torch.float32 if mel_spec_type == "bigvgan" else None
    if dtype is None:
        dtype = (torch.float16 if "cuda" in device and torch.cuda.get_device_properties(device).major >= 7
                 and not torch.cuda.get_device_name().endswith("[ZLUDA]") else torch.float32)
    # opt2: every parameter is overwritten by the checkpoint below (strict load), so the random initialisation of 337M parameters (5.3 s of CPU)
    # is skipped, and the cast to fp16 happens before the copy to the GPU (half the bytes; the same IEEE rounding as casting on the GPU).
    # Buffers that are not in the checkpoint (mel filter bank, window, rotary frequencies) are computed exactly as before. Verified: every
    # parameter and buffer bit-identical to utils_infer.load_model. F5_FAST_INIT=0 = the original order.
    import os
    fast = os.environ.get("F5_FAST_INIT", "1") != "0"
    with (_no_init() if fast else _nullctx()):
        model = CFM(transformer=model_cls(**model_cfg, text_num_embeds=vocab_size, mel_dim=100),
                    mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100, target_sample_rate=24000, mel_spec_type=mel_spec_type),
                    odeint_kwargs=dict(method=ode_method), vocab_char_map=vocab_char_map)
    model = model.to(dtype).to(device) if fast else model.to(device).to(dtype)
    ckpt = load_file(ckpt_path, device=device) if str(ckpt_path).endswith(".safetensors") else torch.load(ckpt_path, map_location=device, weights_only=True)
    if str(ckpt_path).endswith(".safetensors"):
        ckpt = {"ema_model_state_dict": ckpt} if use_ema else {"model_state_dict": ckpt}
    if use_ema:
        sd = {k.replace("ema_model.", ""): v for k, v in ckpt["ema_model_state_dict"].items() if k not in ["initted", "step"]}
        for k in ["mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"]:
            sd.pop(k, None)
        model.load_state_dict(sd)
    else:
        model.load_state_dict(ckpt["model_state_dict"])
    del ckpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model.to(device)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _no_init:
    """Inside: torch.nn.init's in-place initialisers do nothing (the tensors keep their freshly allocated memory) — for a model whose every
    parameter is loaded from a checkpoint right after (the same idea as transformers' no_init_weights)."""
    NAMES = ("uniform_", "normal_", "trunc_normal_", "constant_", "ones_", "zeros_", "eye_", "dirac_", "xavier_uniform_", "xavier_normal_",
             "kaiming_uniform_", "kaiming_normal_", "orthogonal_", "sparse_")

    def __enter__(self):
        import torch.nn.init as I
        self.saved = {n: getattr(I, n) for n in self.NAMES if hasattr(I, n)}
        for n in self.saved:
            setattr(I, n, lambda t, *a, **k: t)
        return self

    def __exit__(self, *a):
        import torch.nn.init as I
        for n, f in self.saved.items():
            setattr(I, n, f)
        return False


_REF_CACHE = {}


def _lean_preprocess_ref(ref_audio_orig, ref_text, show_info=print):
    """= utils_infer.preprocess_ref_audio_text (f5-tts 1.1.22) for a given reference text (no ASR)."""
    import hashlib, tempfile
    from pydub import AudioSegment, silence
    with open(ref_audio_orig, "rb") as f:
        h = hashlib.md5(f.read()).hexdigest()
    if h in _REF_CACHE:
        ref_audio = _REF_CACHE[h]
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
        aseg = AudioSegment.from_file(ref_audio_orig)
        segs = silence.split_on_silence(aseg, min_silence_len=1000, silence_thresh=-50, keep_silence=1000, seek_step=10)
        w = AudioSegment.silent(duration=0)
        for s in segs:
            if len(w) > 6000 and len(w + s) > 12000:
                break
            w += s
        if len(w) > 12000:
            segs = silence.split_on_silence(aseg, min_silence_len=100, silence_thresh=-40, keep_silence=1000, seek_step=10)
            w = AudioSegment.silent(duration=0)
            for s in segs:
                if len(w) > 6000 and len(w + s) > 12000:
                    break
                w += s
        aseg = w
        if len(aseg) > 12000:
            aseg = aseg[:12000]
        a = silence.detect_leading_silence(aseg, silence_threshold=-42)
        aseg = aseg[a:]
        b = silence.detect_leading_silence(aseg.reverse(), silence_threshold=-42)
        aseg = (aseg[: len(aseg) - b] if b > 0 else aseg) + AudioSegment.silent(duration=50)
        aseg.export(temp_path, format="wav")
        ref_audio = _REF_CACHE[h] = temp_path
    if not ref_text.strip():
        raise ValueError("reference text required (no ASR in the lean loader)")
    if not ref_text.endswith(". ") and not ref_text.endswith("。"):
        ref_text += " " if ref_text.endswith(".") else ". "
    return ref_audio, ref_text


class Speech:
    def __init__(self, model_dir, device=None, warm=True):
        f5 = self._f5 = _f5()
        load_model, load_vocoder, DiT = f5.load_model, f5.load_vocoder, f5.DiT
        self.dir = Path(model_dir)
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8")) if (self.dir / "config.json").exists() else {}
        self.cfg = cfg
        self.gap_s = cfg.get("gap_seconds", 0.8)
        self.min_gen_s = cfg.get("min_gen_seconds", 0.9)
        self.nfe, self.cfg_strength, self.sway = cfg.get("default_nfe", 32), cfg.get("default_cfg", 2.0), cfg.get("default_sway", 0.0)
        self.epss = cfg.get("epss", True)                            # Empirically Pruned Step Sampling grid (f5_tts default) for nfe in 5,6,7,10,12,16
        self.cfg_until = cfg.get("cfg_until", 1.0)                   # classifier-free guidance only while t < cfg_until (1.0 = every step, the F5 default)
        self.lead_s = cfg.get("lead_seconds", 0.0)                   # extra duration allowance in front of the generated text
        self.ref_tail_s = cfg.get("ref_tail_s", 0.3)                # silence after the reference (F5 itself leaves 50 ms; a reference cut mid-sound loses the first word)
        self.joint_vocoder = cfg.get("joint_vocoder", False)         # decode ref+generated mel together, then cut (avoids the vocoder edge at the cut)
        self.tags = cfg.get("emotion_tags", {})                      # {"happy": "∞", ...}; empty -> checkpoint without emotion control
        self.dsp = cfg.get("emotion_dsp", False)                     # prosody layer after the model: the model's own tag moves pitch only slightly (measured), PSOLA makes the emotion audible
        self.dsp_strength = cfg.get("emotion_dsp_strength", 1.0)
        self.emo_rate = cfg.get("emotion_rate", {})                  # speaking-rate factor at intensity 1 (the same templates the model was trained with): sad slower, happy faster
        self.voices = json.loads((self.dir / "voices.json").read_text(encoding="utf-8"))
        self.vocoder = load_vocoder("vocos", device=self.dev)
        self.model = load_model(DiT, cfg.get("arch", ARCH), str(self.dir / "model.safetensors"), mel_spec_type="vocos", vocab_file=str(self.dir / "vocab.txt"),
                                ode_method="euler", use_ema=True, device=self.dev)
        self.vmap = self.model.vocab_char_map
        self._emb = self.model.transformer.text_embed.text_embed.weight
        self._refs, self.timing = {}, {}
        if warm:
            self.say("ทดสอบ", nfe=4)

    # ------------------------------------------------------------------ voices
    def _voice(self, voice):
        voice = voice or next(iter(self.voices))
        if voice not in self.voices:
            raise KeyError(f"unknown voice {voice!r}; available: {list(self.voices)}")
        if voice not in self._refs:
            import torchaudio
            v = self.voices[voice]
            path, text = self._f5.preprocess_ref_audio_text(str(self.dir / v["ref"]), v["ref_text"], show_info=lambda *_: None)
            a, sr = torchaudio.load(path)
            a = a.mean(0, keepdim=True)
            rms = a.pow(2).mean().sqrt()
            if rms < 0.1:
                a = a * 0.1 / rms
            if sr != 24000:
                a = torchaudio.functional.resample(a, sr, 24000)
            if len(text[-1].encode("utf-8")) == 1:
                text += " "
            dur = a.shape[-1] / 24000
            rate = dur / max(len(text.encode("utf-8")), 1)                       # speaking rate from the speech itself (before padding)
            extra = int(max(self.ref_tail_s - 0.05, 0) * 24000)
            if extra:
                a = torch.cat([a, torch.zeros(1, extra)], 1)
            self._refs[voice] = dict(audio=a.to(self.dev), text=text, dur=dur, rms=float(rms), rate=rate)
        return self._refs[voice]

    # ------------------------------------------------------------------ emotion
    def _tag(self, emotion, intensity):
        """-> (tag symbol or '', alpha, rate multiplier, emotion name or None). Aliases map to a base emotion at a lower intensity."""
        if emotion in ALIASES:
            emotion, k = ALIASES[emotion]; intensity = intensity * k
        if emotion is None or emotion == "neutral" or not self.tags:
            return "", None, 1.0, None
        if emotion not in self.tags:
            raise KeyError(f"unknown emotion {emotion!r}; use one of {EMOTIONS}")
        return self.tags[emotion], intensity, 1.0 + min(intensity, 1.0) * (self.emo_rate.get(emotion, 1.0) - 1.0), emotion

    def _set_intensity(self, tag, alpha):
        i = self.vmap[tag] + 1                                       # F5 shifts token ids by one (0 = padding)
        j = self.vmap[self.tags["neutral"]] + 1 if "neutral" in self.tags else None
        self._saved = (i, self._emb.data[i].clone())
        if alpha != 1.0 and j is not None:
            self._emb.data[i] = self._emb.data[j] + alpha * (self._saved[1] - self._emb.data[j])

    def _restore(self):
        if getattr(self, "_saved", None):
            self._emb.data[self._saved[0]] = self._saved[1]; self._saved = None

    # ------------------------------------------------------------------ generation
    def _sample(self, cond, text, dur, nfe, cfg, sway, epss, cfg_until):
        """Flow-matching sampling. cfg_until >= 1 → f5_tts CFM.sample itself (the reference path). Otherwise the same Euler steps on the same
        time grid, but the unconditional half of classifier-free guidance is skipped for t >= cfg_until (guidance interval: the late, fine-detail
        steps run at batch 1 instead of 2)."""
        m = self.model
        if cfg_until >= 1.0 or cfg < 1e-5:
            return m.sample(cond=cond, text=text, duration=dur, steps=nfe, cfg_strength=cfg, sway_sampling_coef=sway, use_epss=epss)[0]
        from f5_tts.model.utils import get_epss_timesteps, list_str_to_idx
        dt = next(m.parameters()).dtype
        c = m.mel_spec(cond).permute(0, 2, 1).to(dt)
        n_ref = c.shape[1]
        tx = list_str_to_idx(text, m.vocab_char_map).to(c.device)
        dur = max(int(dur), int((tx != -1).sum()) + 1, n_ref + 1)
        step_cond = torch.nn.functional.pad(c, (0, 0, 0, dur - n_ref))
        x = torch.randn(1, dur, m.num_channels, device=c.device, dtype=dt)
        t = get_epss_timesteps(nfe, c.device, dt) if epss else torch.linspace(0, 1, nfe + 1, device=c.device, dtype=dt)
        if sway is not None:
            t = t + sway * (torch.cos(torch.pi / 2 * t) - 1 + t)
        tr = m.transformer
        for k in range(len(t) - 1):
            tk = t[k]
            if float(tk) < cfg_until:
                pc, pu = torch.chunk(tr(x=x, cond=step_cond, text=tx, time=tk, mask=None, cfg_infer=True, cache=True), 2, dim=0)
                v = pc + (pc - pu) * cfg
            else:
                v = tr(x=x, cond=step_cond, text=tx, time=tk, mask=None, drop_audio_cond=False, drop_text=False, cache=True)
            x = x + (t[k + 1] - tk) * v
        tr.clear_cache()
        cm = torch.zeros(1, dur, 1, dtype=torch.bool, device=c.device); cm[:, :n_ref] = True
        return torch.where(cm, step_cond, x)

    def _gen(self, v, text, tag, alpha, speed, gs, nfe, cfg, sway, seed, lead, epss=True, cfg_until=1.0):
        from f5_tts.model.utils import convert_char_to_pinyin
        t0 = time.perf_counter()
        n_gap = text.count(GAP)
        gen_s = max(len(text.replace(GAP, "").encode("utf-8")) * v["rate"] / speed + n_gap * gs, self.min_gen_s) + lead
        full = convert_char_to_pinyin([v["text"] + tag + text])
        ref_len = v["audio"].shape[-1] // 256
        dur = ref_len + int(gen_s * 24000 / 256)
        if seed is not None:
            torch.manual_seed(seed)
        t1 = time.perf_counter()
        if tag:
            self._set_intensity(tag, alpha)
        try:
            with torch.inference_mode():
                mel = self._sample(v["audio"], full, dur, nfe, cfg, sway, epss, cfg_until)
        finally:
            if tag:
                self._restore()
        if self.dev == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.inference_mode():
            mel = mel.to(torch.float32).permute(0, 2, 1)
            wav = self.vocoder.decode(mel if self.joint_vocoder else mel[:, :, ref_len:])
            if self.joint_vocoder:
                wav = wav[:, ref_len * 256:]
            wav = wav * (v["rms"] / 0.1 if v["rms"] < 0.1 else 1.0)
            wav = wav.squeeze().float().cpu().numpy()
        t3 = time.perf_counter()
        for k, x in (("prep", t1 - t0), ("ode", t2 - t1), ("vocoder", t3 - t2)):
            self.timing[k] = self.timing.get(k, 0.0) + x
        return wav

    def say(self, text, voice=None, emotion=None, intensity=0.5, speed=1.0, gap_s=None, nfe=None, cfg=None, sway=None, seed=None, lead=None, prosody=None,
            epss=None, cfg_until=None):
        pieces = [(text, emotion, intensity)] if isinstance(text, str) else [(p[0], p[1] if len(p) > 1 else emotion, p[2] if len(p) > 2 else intensity) for p in text]
        v = self._voice(voice)
        nfe, cfg = nfe or self.nfe, self.cfg_strength if cfg is None else cfg
        sway = self.sway if sway is None else sway
        lead = self.lead_s if lead is None else lead
        epss = self.epss if epss is None else epss
        cfg_until = self.cfg_until if cfg_until is None else cfg_until
        gs = self.gap_s if gap_s is None else gap_s
        self.timing = {}
        out, sr = [], 24000
        for t, emo, inten in pieces:
            t = normalize(t)
            if not t:
                raise ValueError("empty text")
            if len(t) > 400:
                raise ValueError("text too long (max 400 characters)")
            tag, alpha, rm, ename = self._tag(emo, inten)
            use_dsp = ename in TEMPLATE and (self.dsp if prosody is None else prosody)
            if use_dsp:
                rm = 1.0                                                  # the PSOLA layer applies the tempo itself
            for seg in self._segments(t, v["rate"], speed * rm, gs):
                w = self._gen(v, seg, tag, alpha, speed * rm, gs, nfe, cfg, sway, seed, lead, epss, cfg_until)
                if use_dsp:
                    w = emotionize(w, ename, min(alpha, 1.0) * self.dsp_strength, sr)
                out.append(w); out.append(np.zeros(int(0.12 * sr), np.float32))
        return np.concatenate(out[:-1]), sr

    @staticmethod
    def _segments(text, rate, speed, gs, max_s=13.0):
        parts, cur = re.split(r"(?<=[\.\?!])\s+|\n", text), ""
        segs = []
        for p in parts:
            cand = (cur + " " + p).strip()
            est = len(cand.replace(GAP, "").encode("utf-8")) * rate / speed + cand.count(GAP) * gs
            if cur and est > max_s:
                segs.append(cur); cur = p
            else:
                cur = cand
        return segs + [cur] if cur else segs

    @staticmethod
    def save(path, wav, sr):
        sf.write(path, wav, sr, subtype="PCM_16")
