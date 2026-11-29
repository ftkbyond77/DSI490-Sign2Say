"""Extractor A/B (phase 4 hand fix): MediaPipe Holistic as before vs + the full-frame hand fill (modules/hand_recovery.HandFill).

  recall  : a webcam clip with per-second labels of how many hands are visible → hand recall / both-found / false hands per variant
            python scripts/extractor_eval.py recall clip.mp4 labels.json
  sign    : recorded test videos → extract (fill off / on) → the production SignPipeline → what changes in the words + label accuracy
            python scripts/extractor_eval.py sign out.json   (data_test: jack_test word clips (label = folder), iphone_test, teacher_clips, sentence clips)
Run where mediapipe + onnxruntime are installed (e.g. inside the sign-api image with the repository mounted at /repo).
"""
import glob, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
MODEL = ROOT / "models" / "model-v12"
HOL = MODEL / "mediapipe" / "holistic_landmarker.task"


def extract(path, fill):
    os.environ["THAISLM_HAND_FILL"] = "1" if fill else "0"
    from modules.mediapipe_pose import extract as ex
    return ex(str(path), fps=25.0, model_path=str(HOL), normalize=False)


def hands_frac(raw):
    L = np.abs(raw["lh"]).sum((1, 2)) > 0; R = np.abs(raw["rh"]).sum((1, 2)) > 0
    return float(L.mean()), float(R.mean()), float((L & R).mean())


def recall(clip, labels):
    lab = {int(k): v for k, v in json.load(open(labels)).items()}
    for fill in (False, True):
        t = time.perf_counter(); raw = extract(clip, fill); ms = (time.perf_counter() - t) * 1000 / len(raw["t"])
        L = np.abs(raw["lh"]).sum((1, 2)) > 0; R = np.abs(raw["rh"]).sum((1, 2)) > 0
        sec = np.minimum(raw["t"].astype(int), max(lab)); E = np.array([lab[s] for s in sec]); D = L.astype(int) + R.astype(int)
        print(f"fill={int(fill)}: hand recall {np.minimum(D, E).sum() / E.sum():.3f} | 2 visible: both {(D[E == 2] == 2).mean():.2f} | "
              f"1 visible: found {(D[E == 1] >= 1).mean():.2f} | 0 visible: false {(D[E == 0] > 0).mean():.2f} | {ms:.0f} ms/frame", flush=True)


def label_of(path):
    p = Path(path)
    if "jack_test" in p.parts and p.parent.name[:3].rstrip("_").isdigit():
        return p.parent.name.split("_", 1)[1]
    if p.parent.name == "teacher_clips":
        return p.stem.split("_")[0]
    return None


def variants(raw, gap_s=0.5):
    """one extraction with the fill ON + its mask → {off, all, prune} raw dicts. off = the filled hands removed = exactly the old extractor
    (the fill only adds hands to sides Holistic returned empty and feeds nothing back)."""
    from modules.hand_recovery import keep_fill
    out = {"all": raw}
    off = dict(raw); pr = dict(raw)
    for j, k in enumerate(("lh", "rh")):
        f = raw["filled"][:, j]
        off[k] = raw[k].copy(); off[k][f] = 0
        has = np.abs(raw[k]).sum((1, 2)) > 0
        drop = f & ~keep_fill(f, has, raw["t"], gap_s)
        pr[k] = raw[k].copy(); pr[k][drop] = 0
    out["off"], out["prune"] = off, pr
    return out


def sign(out_path):
    from modules.pipeline import SignPipeline
    p = SignPipeline(MODEL, backend="onnx", device="cpu", vocab="conversation", use_llm=False)
    gap = float(p.spot_all.get("hand_gap_s", 0.5))
    clips = sorted(glob.glob(str(ROOT / "data_test" / "jack_test" / "*" / "*.mp4"))) + sorted(glob.glob(str(ROOT / "data_test" / "iphone_test" / "*" / "*" / "*.MOV")))         + sorted(glob.glob(str(ROOT / "data_test" / "teacher_clips" / "*.mp4"))) + sorted(glob.glob(str(ROOT / "data_test" / "*.mp4")))
    V = ("off", "all", "prune")
    rows = []
    for c in clips:
        raw = extract(c, True)
        if raw is None:
            continue
        r = {}
        for v, rv in variants(raw, gap).items():
            res = p.run(c, raw=rv, alphabet="en")
            segs = [(s["nearest"], s["status"], round(float(s.get("p_correct", 0)), 3)) for s in res["segments"] if s["status"] != "transition"]
            r[v] = dict(hands=hands_frac(rv), segs=segs)
        lab = label_of(c)
        row = dict(clip=os.path.relpath(c, ROOT), label=lab)
        for v in V:
            shown = [w for w, st, pp in r[v]["segs"] if st == "accepted" or pp >= 0.8]
            row[v] = dict(hands=r[v]["hands"], segs=r[v]["segs"], shown=shown)
            if lab:
                row[v].update(correct_shown=lab in shown, correct_top=lab in [w for w, _, _ in r[v]["segs"]], wrong_shown=sum(w != lab for w in shown))
        rows.append(row)
        print(f"{row['clip'][-55:]:55s} both " + " ".join(f"{v} {row[v]['hands'][2]:.2f}" for v in V) + " | shown " + " / ".join(f"{v}:{row[v]['shown']}" for v in V)
              + (f" | label {lab}" if lab else ""), flush=True)
    labd = [r for r in rows if r["label"]]
    summ = dict(clips=len(rows), labelled=len(labd))
    for v in V:
        summ[v] = dict(shown_changed_vs_off=sum(r[v]["shown"] != r["off"]["shown"] for r in rows), segs_changed_vs_off=sum(r[v]["segs"] != r["off"]["segs"] for r in rows),
                       correct_shown=sum(r[v]["correct_shown"] for r in labd), correct_top=sum(r[v]["correct_top"] for r in labd),
                       wrong_shown=sum(r[v]["wrong_shown"] for r in labd), both_hands=float(np.mean([r[v]["hands"][2] for r in rows])))
    print(json.dumps(summ, ensure_ascii=False))
    Path(out_path).write_text(json.dumps(dict(summary=summ, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "recall":
        recall(sys.argv[2], sys.argv[3])
    else:
        sign(sys.argv[2])
