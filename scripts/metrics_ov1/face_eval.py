"""metrics-ov1 · Face model measurement (nothing tuned). Production folder models/face-model-ravhead-v1 on the FER2013 PublicTest/PrivateTest
images (FER2013-Data/test, 7 classes, never used for training the head; the 48px member trained on FER2013 train). Per class precision / recall /
F1, confusion matrix, macro-F1, unknown rate, per-class sample grid (correct + wrong). Three read-outs:
  A. frame ensemble (48px FER+ net + 96px HSEmotion B2, deployment neutral prior)  B. + RAVDESS picture head (single-frame window)  C. members alone
  python scripts/metrics_ov1/face_eval.py [--per-class 0] -> cache/ov1/face_fer2013.json, cache/ov1/face_samples/*.png"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import cv2
from modules.face_fer import FaceFER, CLASSES
OUT = ROOT / "cache" / "ov1"; OUT.mkdir(parents=True, exist_ok=True)

def metrics(y, pred, K=7):
    cm = np.zeros((K, K), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    prec = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return dict(acc=float(cm.diagonal().sum() / cm.sum()), macro_f1=float(f1.mean()), macro_recall=float(rec.mean()),
                per_class={CLASSES[k]: dict(n=int(cm[k].sum()), precision=float(prec[k]), recall=float(rec[k]), f1=float(f1[k])) for k in range(K)},
                confusion=cm.tolist())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-class", type=int, default=0); a = ap.parse_args()
    m = FaceFER(ROOT / "models" / "face-model-ravhead-v1", threads=4)
    files, y = [], []
    for k, c in enumerate(CLASSES):
        fs = sorted((ROOT / "FER2013-Data" / "test" / c).glob("*.jpg"))
        if a.per_class: fs = fs[:a.per_class]
        files += fs; y += [k] * len(fs)
    y = np.array(y); print(len(files), "images", flush=True)
    g48 = np.stack([cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]).astype(np.uint8)
    g96 = np.stack([cv2.resize(g, (96, 96), interpolation=cv2.INTER_CUBIC) for g in g48]).astype(np.uint8)
    P, Pv = np.zeros((len(y), 7)), None
    VEC = np.zeros((len(y), 21)); t0 = time.time()
    for i in range(0, len(y), 256):
        P[i:i + 256] = m.probs(g48[i:i + 256], list(g96[i:i + 256])); VEC[i:i + 256] = m._vecs
        print(i, round(time.time() - t0), flush=True)
    # B: head over a single-frame window
    PH = np.zeros_like(P)
    for i in range(len(y)):
        PH[i] = m.head.apply(P[i:i + 1], VEC[i:i + 1], np.array([0.0]), np.array([1.0]), [])[0]
    np.savez_compressed(OUT / "face_probs.npz", P=P, PH=PH, y=y)
    R = dict(n=int(len(y)), model=m.version)
    R["A_ensemble"] = metrics(y, P.argmax(1)); R["B_ensemble_head"] = metrics(y, PH.argmax(1))
    R["A_ensemble"]["unknown_rate"] = float(np.mean([not m.judge(p, 1.0)["valid"] for p in P]))
    R["B_ensemble_head"]["unknown_rate"] = float(np.mean([not m.judge(p, 1.0)["valid"] for p in PH]))
    # deployed answer: accepted (non-unknown) frames only
    for key, Q in (("A_ensemble", P), ("B_ensemble_head", PH)):
        v = np.array([m.judge(p, 1.0)["valid"] for p in Q])
        R[key]["acc_on_answered"] = float((Q.argmax(1)[v] == y[v]).mean()); R[key]["coverage"] = float(v.mean())
    # members alone (no prior)
    from modules.face_fer import softmax
    z48 = np.concatenate([m.members[0].logits(g48[i:i + 512], None) for i in range(0, len(y), 512)])
    R["C_member48_only"] = metrics(y, (softmax(z48, 0.7) + m.bias).argmax(1))
    # samples: for each class 4 correct + 4 wrong (deterministic: by index spread), annotated with the B read-out
    sd = OUT / "face_samples"; sd.mkdir(exist_ok=True); rows = []
    predB = PH.argmax(1)
    for k, c in enumerate(CLASSES):
        idx = np.where(y == k)[0]; ok = idx[predB[idx] == k]; bad = idx[predB[idx] != k]
        pick = list(ok[np.linspace(0, len(ok) - 1, 4).astype(int)]) + list(bad[np.linspace(0, max(len(bad) - 1, 0), 4).astype(int)] if len(bad) else [])
        tiles = []
        for i in pick:
            im = cv2.cvtColor(cv2.resize(g48[i], (144, 144), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
            col = (60, 160, 60) if predB[i] == k else (50, 50, 200)
            cv2.rectangle(im, (0, 0), (143, 143), col, 3)
            cv2.putText(im, f"{CLASSES[predB[i]]} {PH[i].max():.2f}", (4, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            tiles.append(im)
        while len(tiles) < 8: tiles.append(np.full((144, 144, 3), 255, np.uint8))
        cv2.imwrite(str(sd / f"{c}.png"), np.hstack(tiles))
        rows.append(dict(cls=c, files=[str(files[i].name) for i in pick]))
    R["sample_files"] = rows
    (OUT / "face_fer2013.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    for key in ("A_ensemble", "B_ensemble_head", "C_member48_only"):
        print(key, round(R[key]["acc"], 3), round(R[key]["macro_f1"], 3), {c: round(v["recall"], 2) for c, v in R[key]["per_class"].items()})

if __name__ == "__main__":
    main()
