"""Phase-4 latency · TTS inference benchmark (model only, warm, one variable at a time).

Loads models/Speech-model-v4-TTS once (same checkpoint, same reference voice, same seed) and synthesises a fixed sentence set under
several sampler configurations; per clip: ODE (flow-matching sampling) time, Vocos time, total, audio length, RTF, peak VRAM. WAVs are kept
so tts_quality.py can score them (local Thai Whisper ASR → CER, final-word completeness) against the baseline config.

  python scripts/latency_opt/tts_bench.py --out cache/latency_opt/tts [--configs base,epss7,...] [--voices male,female] [--reps 3]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np, soundfile as sf, torch

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "Speech-model-v4-TTS"
sys.path.insert(0, str(MODEL))
sys.stdout.reconfigure(encoding="utf-8")
from tts import Speech  # noqa: E402

# sentences the sign side really produces (short daily phrases) + longer ones (tts_eval / metrics-ov1 set)
SENT = ["ฉันชอบแมว", "ผมหิวแล้ว", "คุณชอบไหม", "วันนี้ฝนตก", "อยากกินข้าว", "ขอน้ำหน่อย", "พ่อดื่มน้ำ", "ฉันรักเพื่อน", "ฉันรักแม่", "สวัสดีครับ",
        "ไปทานข้าวด้วยกันมั้ย", "ฉันปลอบเพื่อนร้องไห้", "พรุ่งนี้ฉันจะไปตลาดกับแม่", "วันนี้คุณไปโรงเรียนหรือเปล่า", "น้องกินขนมอร่อยมาก",
        "เมื่อวานฉันไปหาหมอที่โรงพยาบาล", "ฉันอยากไปโรงพยาบาลเพราะรู้สึกไม่ค่อยสบาย", "ขอบคุณมากนะคะ ที่ช่วยสอนภาษามือให้ฉัน",
        "สวัสดีครับ วันนี้อากาศดีมาก ไปเดินเล่นที่สวนสาธารณะกันไหม", "พรุ่งนี้ตอนเช้าเจ็ดโมงครึ่ง เราจะนั่งรถไฟไปเชียงใหม่"]

# name -> sampler settings (nfe, sway, cfg, epss, cfg_until); base = what production runs today (config.json: 16 steps, EPSS grid, cfg 2, sway 0)
CONFIGS = {
    "base": dict(nfe=16),
    "uni16": dict(nfe=16, epss=False),
    "epss12": dict(nfe=12),
    "epss10": dict(nfe=10),
    "epss7": dict(nfe=7),
    "epss6": dict(nfe=6),
    "epss7_sway": dict(nfe=7, sway=-1.0),
    "base_cfgcut": dict(nfe=16, cfg_until=0.5),
    "epss7_cfgcut": dict(nfe=7, cfg_until=0.5),
    "epss6_sway": dict(nfe=6, sway=-1.0),
    "epss10_sway": dict(nfe=10, sway=-1.0),
    "epss12_sway": dict(nfe=12, sway=-1.0),
    "epss5_sway": dict(nfe=5, sway=-1.0),
    "epss7_sway_cfgcut": dict(nfe=7, sway=-1.0, cfg_until=0.5),
    "epss6_sway_cfgcut": dict(nfe=6, sway=-1.0, cfg_until=0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "cache" / "latency_opt" / "tts"))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--voices", default="male,female")
    ap.add_argument("--reps", type=int, default=2, help="timed repeats per clip (the first synthesis of each clip is also the saved WAV)")
    ap.add_argument("--emotion", default=None)
    ap.add_argument("--seed", type=int, default=1234, help="seed of clip i = seed + i (a second round with another seed checks that a result is not one lucky draw)")
    ap.add_argument("--n-sent", type=int, default=len(SENT), help="only the first n sentences (the short daily phrases come first)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    s = Speech(MODEL, device=dev, warm=False)
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
               dtype=str(next(s.model.parameters()).dtype))
    print(env, flush=True)
    for v in a.voices.split(","):                       # warm-up: kernels + both references
        s.say("สวัสดีครับ วันนี้อากาศดี", voice=v); s.say("ทดสอบ", voice=v, nfe=7)
    rows = []
    for name in a.configs.split(","):
        c = CONFIGS[name]
        (out / name).mkdir(exist_ok=True)
        for v in a.voices.split(","):
            for i, txt in enumerate(SENT[:a.n_sent]):
                ts = []
                for r in range(a.reps):
                    if dev == "cuda":
                        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                    t = time.perf_counter()
                    y, sr = s.say(txt, voice=v, emotion=a.emotion, seed=a.seed + i, **c)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    ts.append(dict(total=time.perf_counter() - t, **{k: x for k, x in s.timing.items()}))
                    if r == 0:
                        sf.write(out / name / f"{v}_{i:02d}.wav", y, sr, subtype="PCM_16")
                tm = {k: float(np.median([x[k] for x in ts])) for k in ts[0]}
                dur = len(y) / sr
                rows.append(dict(config=name, voice=v, i=i, text=txt, audio_s=dur, rtf=tm["total"] / dur,
                                 vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else 0, **{f"{k}_ms": x * 1000 for k, x in tm.items()}))
        sel = [r for r in rows if r["config"] == name]
        print(f"{name:14s} total p50 {np.median([r['total_ms'] for r in sel]):6.0f} ms  ode {np.median([r['ode_ms'] for r in sel]):6.0f}  "
              f"voc {np.median([r['vocoder_ms'] for r in sel]):5.0f}  rtf {np.median([r['rtf'] for r in sel]):.3f}  vram {max(r['vram_mb'] for r in sel):.0f} MB", flush=True)
    (out / "bench.json").write_text(json.dumps(dict(env=env, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
