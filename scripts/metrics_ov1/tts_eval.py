"""metrics-ov1 · TTS measurement of the DEPLOYED service (docker tts via the gateway, /v1/speak; nothing tuned).
 1. Intelligibility: 23 fixed Thai sentences x {male, female}, neutral -> ASR (ElevenLabs scribe_v2, cached/capped; local fallback) -> CER / WER vs the input text
 2. Emotion: 4 sentences x 7 emotions (intensity 0.5, male) -> ASR-CER per emotion + acoustic profile (F0 mean / range, RMS, chars per second) vs neutral
 3. Latency / RTF (client wall time, warm): 1 / 3 / 6 s sentences x 5 repeats (+1 discarded warm-up), p50 / p95
  python scripts/metrics_ov1/tts_eval.py [--url http://127.0.0.1:8080/tts] -> cache/ov1/tts.json"""
import argparse, io, json, sys, time, wave, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.path.append(str(ROOT / "cache" / "side_api"))
sys.stdout.reconfigure(encoding="utf-8")
import e2e_eval as E
import httpx, librosa
OUT = ROOT / "cache" / "ov1"
sys.path.insert(0, str(ROOT / "TTS-Lab")); import importlib.util
spec = importlib.util.spec_from_file_location("ttsev", ROOT / "TTS-Lab" / "evaluate.py")
SENT = ["สวัสดีครับ วันนี้อากาศดีมาก ไปเดินเล่นที่สวนสาธารณะกันไหม", "ฉันอยากไปโรงพยาบาลเพราะรู้สึกไม่ค่อยสบาย", "คุณแม่ทำอาหารอร่อยมากเลยค่ะ ฉันชอบกินข้าวผัดที่สุด",
        "พรุ่งนี้ตอนเช้าเจ็ดโมงครึ่ง เราจะนั่งรถไฟไปเชียงใหม่", "ขอบคุณมากนะคะ ที่ช่วยสอนภาษามือให้ฉัน", "ทำไมวันนี้ถึงมาสายล่ะ มีอะไรเกิดขึ้นหรือเปล่า",
        "เด็กๆ ดีใจมากเมื่อได้รับของขวัญวันเกิดจากคุณพ่อ", "ฉันชอบแมว", "ผมชอบแมว", "ฉันรักแม่", "ผมหิวแล้ว", "คุณชอบไหม", "วันนี้ฝนตก", "อยากกินข้าว", "ขอน้ำหน่อย",
        "พ่อดื่มน้ำ", "ฉันรักเพื่อน", "ไปทานข้าวด้วยกันมั้ย", "ฉันปลอบเพื่อนร้องไห้", "พรุ่งนี้ฉันจะไปตลาดกับแม่", "วันนี้คุณไปโรงเรียนหรือเปล่า", "น้องกินขนมอร่อยมาก", "เมื่อวานฉันไปหาหมอที่โรงพยาบาล"]
EMO_S = ["ฉันไม่คิดว่าจะเป็นแบบนี้", "วันนี้เป็นวันที่ฉันรอคอยมานาน", "เขาบอกว่าพรุ่งนี้จะมาที่บ้านเรา", "คุณพูดอย่างนั้นกับฉันได้อย่างไร"]
EMOS = ["neutral", "happy", "sad", "angry", "fear", "disgust", "surprise"]
LAT = {"1s": "ฉันชอบแมว", "3s": "วันนี้อากาศดีมาก ไปเดินเล่นที่สวนสาธารณะกันไหม", "6s": "พรุ่งนี้ตอนเช้าเจ็ดโมงครึ่ง เราจะนั่งรถไฟไปเชียงใหม่ แล้วค่อยไปหาคุณยายที่บ้านสวน"}

def speak(url, text, voice, emotion=None, intensity=0.5):
    t = time.perf_counter()
    r = httpx.post(f"{url}/v1/speak", json=dict(text=text, voice=voice, emotion=emotion, intensity=intensity), timeout=180); r.raise_for_status()
    ms = (time.perf_counter() - t) * 1000
    with wave.open(io.BytesIO(r.content)) as w:
        dur = w.getnframes() / w.getframerate()
    return r.content, dur, ms

def acoustic(wav):
    y, sr = librosa.load(io.BytesIO(wav), sr=16000)
    f0 = librosa.yin(y, fmin=60, fmax=450, sr=sr, frame_length=1024)
    rms = librosa.feature.rms(y=y, frame_length=1024)[0]
    v = rms > 0.3 * np.median(rms[rms > 0.02]) if (rms > 0.02).any() else np.ones_like(rms, bool)
    v = v[:len(f0)]; f = f0[:len(v)][v]
    return dict(f0_mean=float(np.mean(f)), f0_std=float(np.std(f)), rms=float(np.mean(rms[rms > 0.02])) if (rms > 0.02).any() else 0.0)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8080/tts"); ap.add_argument("--max-asr", type=int, default=150); a = ap.parse_args()
    asr = E.ASR("elevenlabs", a.max_asr); R = dict(url=a.url, health=httpx.get(f"{a.url}/v1/health").json())
    speak(a.url, "ทดสอบ", "male")                                      # warm-up
    rows = []
    def judged(text, voice, emo, grp):
        wav, dur, ms = speak(a.url, text, voice, emo)
        key = hashlib.sha1(f"ov1|{text}|{voice}|{emo}".encode()).hexdigest()
        tr = asr(key, wav, dur)
        row = dict(group=grp, text=text, voice=voice, emotion=emo, audio_s=dur, wall_ms=ms, asr=tr["text"], asr_src=tr["asr"], **acoustic(wav))
        if tr["text"] is not None:
            row["cer"] = E.cer(text, tr["text"]); row["wer"] = E.wer(text, tr["text"])
        rows.append(row); return row
    for v in ("male", "female"):
        for s in SENT:
            judged(s, v, None, f"neutral_{v}")
        print(v, "done", asr.calls, flush=True)
    for e in EMOS:
        for s in EMO_S:
            judged(s, "male", None if e == "neutral" else e, f"emo_{e}")
        print(e, "done", asr.calls, flush=True)
    lat = {}
    for k, t in LAT.items():
        for v in ("male", "female"):
            ms, d = [], []
            for i in range(6):
                _, dur, m = speak(a.url, t + ("" if i < 1 else ""), v, None, 0.5 + 0.0001 * i)   # distinct intensity -> no server cache
                if i: ms.append(m); d.append(dur)
            lat[f"{k}_{v}"] = dict(text=t, audio_s=float(np.mean(d)), p50_ms=float(np.percentile(ms, 50)), p95_ms=float(np.percentile(ms, 95)), rtf=float(np.mean(ms) / 1000 / np.mean(d)))
    R["rows"] = rows; R["latency"] = lat
    def agg(sel):
        s = [r for r in rows if sel(r) and "cer" in r]
        return dict(n=len(s), CER=float(np.mean([r["cer"] for r in s])), CER_median=float(np.median([r["cer"] for r in s])), WER=float(np.mean([r["wer"] for r in s])),
                    exact=float(np.mean([r["cer"] == 0 for r in s])), audio_s=float(np.mean([r["audio_s"] for r in s])),
                    rtf=float(np.sum([r["wall_ms"] for r in s]) / 1000 / np.sum([r["audio_s"] for r in s])),
                    chars_per_s=float(np.mean([len(E.norm(r["text"])) / r["audio_s"] for r in s])), f0_mean=float(np.mean([r["f0_mean"] for r in s])),
                    f0_std=float(np.mean([r["f0_std"] for r in s])), rms=float(np.mean([r["rms"] for r in s])))
    R["summary"] = {g: agg(lambda r, g=g: r["group"] == g) for g in sorted({r["group"] for r in rows})}
    R["asr_calls"], R["asr_src"] = asr.calls, sorted({r["asr_src"] for r in rows})
    (OUT / "tts.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, v in R["summary"].items(): print(g, {k: round(x, 3) for k, x in v.items()})
    for k, v in lat.items(): print(k, {kk: round(x, 3) if isinstance(x, float) else x for kk, x in v.items() if kk != "text"})
if __name__ == "__main__":
    main()
