"""metrics-ov3 · system performance of the v12 sign service, in-process (same SignPipeline / ONNX Runtime the API workers run).
Replays recorded browser utterances (landmarks only; cache/replay_src + cache/live_requests) through landmarks_from_browser -> run_landmarks.
 - end-to-end latency = request in -> result out (schema + tagger + spotting + face cues + language); RTF = compute / signed-video length
 - failure = exception or empty/invalid result
 - throughput = utterances/s with 1, 2, 4 concurrent callers (threads share one ORT session set; the Go front door adds workers, see go_adoption_v1)
 - resources = this process CPU% (psutil, over all cores) and RSS while replaying
-> artifacts/reports/metrics_ov3_perf.json
"""
import sys, os, json, gzip, glob, time, threading
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, psutil
from modules.pipeline import SignPipeline
N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
files = sorted(glob.glob(str(ROOT / "cache/replay_src/*.json.gz"))); live = sorted(glob.glob(str(ROOT / "cache/live_requests/*.json.gz")))
files += live[::max(1, len(live) // N)][:N]
utts = []
for f in files:
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if len(d["frames"]) < 10 or d["frames"][-1]["t"] - d["frames"][0]["t"] > 15000: continue
    utts.append(d)
utts = utts[:N]
print("utterances", len(utts), flush=True)
proc = psutil.Process()
p = SignPipeline(ROOT / "models/model-v12", backend="onnx", device="cpu", vocab="conversation", use_llm=False)
def once(d):
    t0 = d["frames"][0]["t"]
    fr = [{**f, "t": f["t"] - t0} for f in d["frames"]]
    t = time.perf_counter()
    raw = p.landmarks_from_browser(fr, (d["height"], d["width"]))
    r = p.run_landmarks(raw, title="camera", alphabet=d.get("alphabet", "en"))
    ms = (time.perf_counter() - t) * 1000
    return ms, (fr[-1]["t"] - fr[0]["t"]) / 1000.0, r
for d in utts[:3]: once(d)                      # warm-up (not counted)
rows, fails = [], 0
proc.cpu_percent(None); rss0 = proc.memory_info().rss; rss_max = rss0; cpu_samples = []
t_start = time.perf_counter()
for d in utts:
    try:
        ms, sec, r = once(d)
        ok = isinstance(r, dict) and "segments" in r
        rows.append((ms, sec, ok)); fails += (not ok)
    except Exception as e:  # noqa
        fails += 1; print("fail", type(e).__name__, str(e)[:100], flush=True)
    cpu_samples.append(proc.cpu_percent(None)); rss_max = max(rss_max, proc.memory_info().rss)
wall = time.perf_counter() - t_start
ms = np.array([r[0] for r in rows]); sec = np.array([r[1] for r in rows])
out = dict(n=len(utts), failures=int(fails), failure_rate=fails / max(len(utts), 1), latency_ms=dict(p50=float(np.percentile(ms, 50)), p90=float(np.percentile(ms, 90)),
           p95=float(np.percentile(ms, 95)), mean=float(ms.mean())), input_s=dict(p50=float(np.percentile(sec, 50)), mean=float(sec.mean())),
           RTF=dict(mean=float((ms / 1000 / sec).mean()), p50=float(np.median(ms / 1000 / sec)), pooled=float(ms.sum() / 1000 / sec.sum())),
           sequential_throughput_req_s=len(utts) / wall, cpu_pct_of_machine=float(np.mean(cpu_samples) / psutil.cpu_count()), cpu_cores=psutil.cpu_count(),
           rss_gb_start=rss0 / 1e9, rss_gb_peak=rss_max / 1e9)
# concurrency
conc = {}
for k in (1, 2, 4):
    q = list(utts); lock = threading.Lock(); done = []; errs = [0]
    def work():
        while True:
            with lock:
                if not q: return
                d = q.pop()
            try:
                m, s, r = once(d); done.append(m)
            except Exception: errs[0] += 1
    t = time.perf_counter(); th = [threading.Thread(target=work) for _ in range(k)]
    [x.start() for x in th]; [x.join() for x in th]; w = time.perf_counter() - t
    conc[k] = dict(throughput_req_s=len(done) / w, p50_ms=float(np.percentile(done, 50)), p90_ms=float(np.percentile(done, 90)), errors=errs[0])
    print("conc", k, conc[k], flush=True)
out["concurrency_in_process"] = conc
out["rss_gb_peak"] = max(out["rss_gb_peak"], proc.memory_info().rss / 1e9)
(ROOT / "artifacts/reports/metrics_ov3_perf.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
