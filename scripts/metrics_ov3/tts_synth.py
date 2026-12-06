"""metrics-ov3 · synthesise the 23 standard Thai sentences x male/female with Speech-model-v4-TTS directly (env 490-TTS, GPU):
wall time, RTF = generation time / audio length, peak GPU memory. wavs -> cache/ov3_tts/, rows -> cache/ov3_tts/rows.json"""
import sys, json, time, io, wave
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "models/Speech-model-v4-TTS")); sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
import torch, numpy as np
from tts import Speech
texts = []
for r in json.load(open(ROOT / "cache/ov1/tts.json", encoding="utf-8"))["rows"]:
    if r["group"] == "neutral_male": texts.append(r["text"])
s = Speech(str(ROOT / "models/Speech-model-v4-TTS"))
torch.cuda.reset_peak_memory_stats()
s.say("ทดสอบระบบ", voice="male")                       # warm-up
rows = []
for i, t in enumerate(texts):
    for v in ("male", "female"):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        wav, sr = s.say(t, voice=v)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
        f = ROOT / f"cache/ov3_tts/s{i:02d}_{v}.wav"; s.save(str(f), wav, sr)
        dur = len(wav) / sr
        rows.append(dict(i=i, voice=v, text=t, wav=f.name, audio_s=dur, gen_ms=ms, rtf=ms / 1000 / dur))
        print(i, v, round(dur, 2), round(ms), round(ms / 1000 / dur, 2), flush=True)
out = dict(rows=rows, gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20, gpu_reserved_mb=torch.cuda.max_memory_reserved() / 2**20, gpu=torch.cuda.get_device_name(0))
json.dump(out, open(ROOT / "cache/ov3_tts/rows.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("RTF mean", np.mean([r["rtf"] for r in rows]), "gpu peak MB", out["gpu_peak_mb"])
