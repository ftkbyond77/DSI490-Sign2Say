"""Go front door · tensor parity: the landmarks the Go front door hands to a worker (webapp/api/go packFrames, unpacked by worker.py) must
equal modules.mediapipe_pose.from_browser BYTE FOR BYTE — for whole utterances (/v1/translate) and per frame with the live rule (/v1/live:
a hand from the browser's full-frame fill is dropped). Random fill flags are added so that rule is exercised.

  python scripts/latency_opt/go_front_tensors.py          (needs Go on PATH; runs `go test -run TestPackDump` in webapp/api/go)"""
import json, os, random, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "webapp" / "api")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2e_bench as eb  # noqa: E402
from modules.mediapipe_pose import from_browser  # noqa: E402

src = (ROOT / "webapp" / "api" / "worker.py").read_text(encoding="utf-8")
ns = {"np": np}
exec("def raw_from_arrays" + src.split("def raw_from_arrays")[1].split("def crops_from")[0], ns)    # the worker's unpacking, without importing app


def main():
    rng = random.Random(0)
    U = []
    for name, d in eb.utterances(40):
        t0 = d["frames"][0]["t"]
        fr = [{**f, "t": f["t"] - t0} for f in d["frames"]]
        for f in fr:
            if rng.random() < 0.2:
                f["fl"] = [rng.randint(0, 1), rng.randint(0, 1)]
        U.append((name, d, fr))
    with tempfile.TemporaryDirectory() as td:
        Path(td, "in.json").write_text(json.dumps([fr for _, _, fr in U]), encoding="utf-8")
        subprocess.run(["go", "test", "-run", "TestPackDump", "-count=1", "."], cwd=ROOT / "webapp" / "api" / "go", check=True,
                       env={**os.environ, "GO_PACK_IN": str(Path(td, "in.json")), "GO_PACK_OUT": td}, capture_output=True)
        bad = 0
        for i, (name, d, fr) in enumerate(U):
            hw = (d["height"], d["width"])
            g, _ = ns["raw_from_arrays"](len(fr), Path(td, f"{i}_0.bin").read_bytes(), hw)
            ref = from_browser(fr, hw)
            ok = all(ref[k].dtype == g[k].dtype and ref[k].tobytes() == g[k].tobytes() for k in ref)
            blob = Path(td, f"{i}_1.bin").read_bytes(); per = len(blob) // len(fr)
            for k, f in enumerate(fr):                                   # live: one message at a time, as app.live
                m = {**f, **{kk: [] for kk, x in zip(("lh", "rh"), f["fl"]) if x}} if f.get("fl") else f
                a = from_browser([m], hw); b, _ = ns["raw_from_arrays"](1, blob[k * per:(k + 1) * per], hw)
                ok &= all(a[kk].tobytes() == b[kk].tobytes() for kk in ("pose", "lh", "rh", "face", "bs", "filled"))
                ok &= np.frombuffer(blob[k * per:k * per + 8], np.float64)[0] == float(f["t"]) / 1000.0
            bad += not ok
            if not ok:
                print("MISMATCH", name)
    print(f"{len(U)} utterances × (whole utterance + per-frame live): {bad} not byte-identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
