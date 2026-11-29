"""metrics-ov1 (2) · overall system (e2e_v12 set, model-v12, face on, LLM off) at three speech filters = the web's `speak_min_p`:
   none (0 = every decoded word is shown / spoken) · 0.5 · 0.8 (the product default).  Same text metrics + speech round trip as scripts/e2e_eval.py.
  python scripts/metrics_ov1/e2e_thr.py [--max-asr 150] -> cache/ov1/e2e_thr.json"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.append(str(ROOT / "cache" / "side_pkgs")); sys.path.append(str(ROOT / "cache" / "side_api"))
sys.stdout.reconfigure(encoding="utf-8")
import e2e_eval as E
from modules.utils import PREP, read_json

THR = [("none", 0.0), ("0.5", 0.5), ("0.8", 0.8)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-asr", type=int, default=150); ap.add_argument("--tts", default="http://127.0.0.1:8080/tts"); a = ap.parse_args()
    import logging; logging.disable(logging.WARNING)
    from modules.mediapipe_pose import load_raw
    from modules.pipeline import SignPipeline
    S = read_json(E.SET)
    pipe = SignPipeline(model_dir=ROOT / "models" / "model-v12", backend="onnx", device="cpu", vocab="conversation", use_llm=False, use_face=True)
    results = [(it, pipe.run_landmarks(load_raw(PREP / it["raw"]))) for it in S["items"]]
    asr = E.ASR("elevenlabs", a.max_asr)
    out = {}
    for tn, t in THR:
        R = []
        for it, r in results:
            face = r.get("face") or {}
            emo = (face.get("affect") or {}).get("emotion") or face.get("emotion")
            signs = [s for s in r.get("segments", []) if s["status"] != "transition"]
            R.append(dict(id=it["id"], part=it["part"], gt=it["gt"], question=it["question"], text=E.spoken_text(r, t), emotion=emo,
                          n_signs=len(signs), n_shown=sum(1 for s in signs if s["status"] == "accepted" or (s.get("p_correct") or 0) >= t)))
        m = {}
        for part in ("all", "tsl51_blind", "rid_blind"):
            rr = [x for x in R if (part == "all" and x["part"] != "negative") or x["part"] == part]
            m[part] = E.text_metrics(rr)
        neg = [x for x in R if x["part"] == "negative"]
        m["negative_spoken"] = sum(1 for x in neg if E.norm(x["text"]).strip()); m["negative_n"] = len(neg)
        ev = [x for x in R if x["part"] != "negative"]
        m["shown_share"] = float(sum(x["n_shown"] for x in ev) / max(sum(x["n_signs"] for x in ev), 1))
        sp = []
        for x in ev:
            if not E.norm(x["text"]).strip():
                continue
            emo = x["emotion"] if x["emotion"] not in (None, "neutral") else None
            try:
                key, wav, d, tms = E.tts(a.tts, x["text"].replace("…", " "), "male", emo, 0.5)
            except Exception as e:  # noqa: BLE001
                print("tts err", str(e)[:80]); continue
            tr = asr(key, wav, d)
            if tr["text"] is not None:
                sp.append(dict(cer_tts=E.cer(x["text"].replace("…", " "), tr["text"]), cer_gt=E.cer(x["gt"], tr["text"]) if x["gt"] else None,
                               wer_gt=E.wer(x["gt"], tr["text"]) if x["gt"] else None, src=tr["asr"], tts_ms=tms, audio_s=d))
        if sp:
            g = [s for s in sp if s["cer_gt"] is not None]
            m["speech"] = dict(n=len(sp), asr_src=sorted({s["src"] for s in sp}), CER_vs_TTS=float(np.mean([s["cer_tts"] for s in sp])),
                               CER_vs_GT=float(np.mean([s["cer_gt"] for s in g])), WER_vs_GT=float(np.mean([s["wer_gt"] for s in g])),
                               audio_s=float(np.mean([s["audio_s"] for s in sp])))
        out[tn] = m
        print(tn, {k: round(v, 3) for k, v in m["all"].items() if isinstance(v, float)}, m.get("speech"), "ASR calls", asr.calls, flush=True)
        (ROOT / "cache" / "ov1" / "e2e_thr.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
