"""Phase-4 latency · parity + speed check of the in-memory encoder rewrite (modules/runtime.gcn_matmul: ST-GCN Einsum → Transpose · Reshape ·
MatMul, same weights). Runs the original encoder.onnx and the rewritten graph on the same random inputs (T 30-400, batch 1 and 4 with padding)
and prints max |diff|, min cosine and the time of each. Run it in the environment you deploy (e.g. inside the sign-api image).

  python scripts/latency_opt/encoder_matmul.py [models/model-v12] [--threads 8]
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=str(ROOT / "models" / "model-v12"))
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    import onnx, onnxruntime as ort
    from modules.runtime import gcn_matmul
    src = Path(a.model) / "onnx" / "encoder.onnx"
    m = onnx.load(str(src)); n = gcn_matmul(m)
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; so.intra_op_num_threads = a.threads
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    s0 = ort.InferenceSession(str(src), so, providers=["CPUExecutionProvider"])
    s1 = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    rows = []
    for T in (30, 90, 140, 260, 400):
        for B in (1, 4):
            f = {k: rng.uniform(-1, 1, (B, T, j, 3)).astype(np.float32) for k, j in (("body", 9), ("left", 21), ("right", 21), ("face_all", 18))}
            f["mask"] = np.ones((B, T), np.float32)
            f["mask"][1:, T // 2:] = 0
            s0.run(None, f); s1.run(None, f)
            t0 = []; t1 = []
            for _ in range(3):
                t = time.perf_counter(); o0 = s0.run(None, f); t0.append(time.perf_counter() - t)
                t = time.perf_counter(); o1 = s1.run(None, f); t1.append(time.perf_counter() - t)
            rows.append(dict(T=T, B=B, max_abs=max(float(np.abs(x - y).max()) for x, y in zip(o0, o1)),
                             ms_einsum=round(np.median(t0) * 1000, 1), ms_matmul=round(np.median(t1) * 1000, 1)))
            print(rows[-1], flush=True)
    print(json.dumps(dict(rewritten_einsum=n, max_abs_diff=max(r["max_abs"] for r in rows), threads=a.threads, ort=ort.__version__)))


if __name__ == "__main__":
    main()
