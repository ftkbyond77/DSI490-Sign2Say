"""Baseline: HSEmotion enet_b2_8 AS DOWNLOADED (its own AffectNet head, contempt dropped, nothing trained by us) on ALL 24 RAVDESS actors,
same samples / metrics as b0v1_24.py and rav_head.py (a sample = mean of its crops' probabilities). B2 logits from cache/ravdess24_feats.
Without a prior and with the head's deployed neutral prior 0.5 (logit bonus).
  python b2_24.py → results/b2_24.json"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "Face-Lab"))
from modules.face_fer import softmax            # noqa: E402
from modules.face_model import EMOTIONS         # noqa: E402
from compare24 import EMO, metrics, spans       # noqa: E402
import rav_head as R                            # noqa: E402

HSE_TO_E = [R.HSE.index(e) for e in EMOTIONS]   # contempt dropped


def main():
    priors = (0.0, 0.5)
    P = {p: [] for p in priors}; y, whole, inten = [], [], []
    for f in sorted(R.DATA.glob("actor_*.npz")):
        z = np.load(f); e = np.load(R.FEAT / f.name); fps = float(z["fps"])
        Z = e["b2"][:, HSE_TO_E].astype(np.float64)
        prob = {p: softmax(Z + np.array([p if c == "neutral" else 0.0 for c in EMOTIONS])) for p in priors}
        t_all, cq, ct, cc = z["t"], z["crop_q"], z["crop_t"], z["crop_clip"]
        for ci in range(len(z["name"])):
            a0, a1 = int(z["off"][ci]), int(z["off"][ci + 1]); tt = t_all[a0:a1]
            for k, (s, en) in enumerate(spans(a1 - a0, fps)):
                sel = (cc == ci) & (cq >= 0.25) & (ct >= tt[s] - 1e-6) & (ct <= tt[min(en, len(tt)) - 1] + 1e-6)
                if not sel.any():
                    sel = (cc == ci) & (cq >= 0.25)
                if not sel.any():
                    sel = cc == ci
                for p in priors:
                    P[p].append(prob[p][sel].mean(0))
                y.append(EMOTIONS.index(EMO[int(z["emotion"][ci])])); whole.append(k == 0); inten.append(int(z["intensity"][ci]))
    y, whole, inten = map(np.array, (y, whole, inten))
    rep = dict(note=__doc__, n_clips=int(whole.sum()))
    for p in priors:
        rep[f"prior {p}"] = r = metrics(np.array(P[p]), y, whole, inten)
        print(f"B2 as downloaded, prior {p}: F1 {r['clips_macro_f1']:.3f} acc {r['clips_acc']:.3f}", {k: round(v, 2) for k, v in r["per_class_recall"].items()}, flush=True)
    (ROOT / "Face-Lab" / "results" / "b2_24.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
