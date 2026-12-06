"""Phase-4 latency · exactness + speed of the face-branch crop cache (modules/face_fer._Member.logits).

Replays what the web does with one utterance's face crops: /v1/face live calls (≤ 12 crops each, while signing), then the whole utterance in
/v1/translate (FaceBranch.process). The result must be IDENTICAL with the cache (FACE_CACHE=1024) and without it (FACE_CACHE=0).

  python scripts/latency_opt/face_cache_check.py [models/face-model-ravhead-v1] [--crops 45]
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def crops_of(n, seed):
    rng = np.random.default_rng(seed)
    pts = (np.c_[np.linspace(500, 700, 68), np.linspace(200, 330, 68)] + rng.normal(0, 2, (68, 2))).ravel().tolist()
    return [dict(t=0.18 * i, g=rng.integers(40, 220, 2304, dtype=np.uint8).tobytes(), g96=rng.integers(40, 220, 9216, dtype=np.uint8).tobytes(),
                 side_px=120.0, occluded=0.0, pts=pts) for i in range(n)]


def run(model_dir, cache, crops, live_upto):
    os.environ["FACE_CACHE"] = str(cache)
    from modules.face_fer import FaceBranch
    fb = FaceBranch(model_dir, threads=2)
    fb.live(crops[:3])                                                   # warm-up (as sign-api start-up)
    state = None
    for i in range(0, live_upto, 12):                                    # the live calls during signing
        state = fb.live(crops[i:min(i + 12, live_upto)], state)["state"]
    segs = [dict(t0=0.0, t1=2.0), dict(t0=2.0, t1=5.0)]
    t = time.perf_counter()
    out = fb.process(crops, segs, 0.0)
    ms = (time.perf_counter() - t) * 1000
    out.pop("latency_ms", None)
    return json.loads(json.dumps(out, default=float)), ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=str(ROOT / "models" / "face-model-ravhead-v1"))
    ap.add_argument("--crops", type=int, default=45)
    a = ap.parse_args()
    crops = crops_of(a.crops, 0)
    live_upto = a.crops - 5                                              # the last ~1 s of crops reaches /translate before any live call
    ref, ms0 = run(a.model, 0, crops, live_upto)
    new, ms1 = run(a.model, 1024, crops, live_upto)
    same = ref == new
    print(json.dumps(dict(identical=same, crops=a.crops, seen_live=live_upto, translate_face_ms_nocache=round(ms0), translate_face_ms_cache=round(ms1),
                          expression=new["summary"]["expression"])))
    if not same:
        for k in ref:
            if ref[k] != new.get(k):
                print("DIFF in", k)
        sys.exit(1)


if __name__ == "__main__":
    main()
