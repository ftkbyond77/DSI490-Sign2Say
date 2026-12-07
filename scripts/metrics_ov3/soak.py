"""metrics-ov3 · soak: 8 passes x 60 replayed utterances (480 requests, in-process): failures, latency drift, RSS drift -> artifacts/reports/metrics_ov3_soak.json"""
import sys, json, gzip, glob, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, psutil
from modules.pipeline import SignPipeline
files = sorted(glob.glob(str(ROOT / "cache/replay_src/*.json.gz"))); live = sorted(glob.glob(str(ROOT / "cache/live_requests/*.json.gz")))
files += live[::max(1, len(live) // 60)][:60]
U = []
for f in files:
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if len(d["frames"]) >= 10 and d["frames"][-1]["t"] - d["frames"][0]["t"] <= 15000: U.append(d)
U = U[:60]; p = SignPipeline(ROOT / "models/model-v12", backend="onnx", device="cpu", vocab="conversation", use_llm=False); proc = psutil.Process()
def once(d):
    t0 = d["frames"][0]["t"]; fr = [{**f, "t": f["t"] - t0} for f in d["frames"]]
    t = time.perf_counter(); r = p.run_landmarks(p.landmarks_from_browser(fr, (d["height"], d["width"])), title="camera", alphabet=d.get("alphabet", "en"))
    return (time.perf_counter() - t) * 1000, isinstance(r, dict) and "segments" in r
for d in U[:3]: once(d)
passes, fails, t_all = [], 0, time.perf_counter()
for k in range(8):
    ms = []
    for d in U:
        try:
            m, ok = once(d); ms.append(m); fails += (not ok)
        except Exception as e: fails += 1
    passes.append(dict(p50=float(np.median(ms)), p90=float(np.percentile(ms, 90)), rss_gb=proc.memory_info().rss / 1e9)); print(k, passes[-1], flush=True)
out = dict(requests=8 * len(U), failures=fails, failure_rate=fails / (8 * len(U)), minutes=(time.perf_counter() - t_all) / 60, passes=passes)
(ROOT / "artifacts/reports/metrics_ov3_soak.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); print(out["failures"], out["minutes"])
