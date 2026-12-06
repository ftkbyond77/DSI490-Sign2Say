"""metrics-ov3 · ASR-WER/CER (ElevenLabs scribe_v2) of the fresh TTS wavs (cache/ov3_tts) vs the input text; synthetic audio only. -> artifacts/reports/metrics_ov3_tts.json"""
import sys, json, wave, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.append(str(ROOT / "cache/side_pkgs")); sys.path.append(str(ROOT / "cache/side_api"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, e2e_eval as E
d = json.load(open(ROOT / "cache/ov3_tts/rows.json", encoding="utf-8"))
asr = E.ASR("elevenlabs", 60)
for r in d["rows"]:
    wav = (ROOT / "cache/ov3_tts" / r["wav"]).read_bytes()
    o = asr("ov3|" + r["wav"] + "|" + r["text"], wav, r["audio_s"]); r["asr"] = o["text"]; r["asr_src"] = o["asr"]
    r["cer"] = E.cer(r["text"], o["text"] or ""); r["wer"] = E.wer(r["text"], o["text"] or "")
R = d["rows"]; res = {}
for g, rs in (("male", [r for r in R if r["voice"] == "male"]), ("female", [r for r in R if r["voice"] == "female"]), ("all", R)):
    res[g] = dict(n=len(rs), CER=float(np.mean([r["cer"] for r in rs])), WER=float(np.mean([r["wer"] for r in rs])), exact=float(np.mean([r["cer"] == 0 for r in rs])),
                  RTF_pooled=sum(r["gen_ms"] for r in rs) / 1000 / sum(r["audio_s"] for r in rs), gen_ms_p50=float(np.median([r["gen_ms"] for r in rs])),
                  audio_s_mean=float(np.mean([r["audio_s"] for r in rs])))
res["gpu"] = d["gpu"]; res["gpu_peak_mb"] = d["gpu_peak_mb"]; res["asr_src"] = sorted({r["asr_src"] for r in R}); res["rows"] = R
(ROOT / "artifacts/reports/metrics_ov3_tts.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: v for k, v in res.items() if k not in ("rows",)})
