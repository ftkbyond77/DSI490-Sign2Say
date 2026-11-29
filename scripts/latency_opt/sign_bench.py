"""Phase-4 latency · Sign recognition benchmark + golden check (in-process, the production pipeline exactly as sign-api builds it).

Replays recorded browser utterances (cache/replay_src + an even sample of cache/live_requests; landmarks only) through
SignPipeline.run_landmarks — the same call /v1/translate makes — and records
  * the full decision output per utterance: every segment's word / status / p / t0 / t1 / top-3 candidates + the sentence (golden)
  * stage timings (schema / tagger / spotting / face / language) and a fine profile of the expensive calls inside them
    (encoder ONNX runs, tagger, gate tagger, span head, exact re-score embeddings, decoder Python).

  python scripts/latency_opt/sign_bench.py save  cache/latency_opt/sign_golden.json [--n 40] [--reps 3]
  python scripts/latency_opt/sign_bench.py check cache/latency_opt/sign_golden.json [--reps 3]     # must report 0 differences
"""
import argparse, glob, gzip, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
MODEL = Path(os.environ.get("THAISLM_MODELS", ROOT / "models" / "model-v12"))


def utterances(n_live=40, names=None):
    src = sorted(glob.glob(str(ROOT / "cache" / "replay_src" / "*.json.gz")))
    live = sorted(glob.glob(str(ROOT / "cache" / "live_requests" / "*.json.gz")))
    files = src + live[::max(1, len(live) // n_live)][:n_live]
    if names:
        byname = {os.path.basename(f): f for f in src + live}
        files = [byname[n] for n in names]
    out = []
    for f in files:
        d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        if len(d["frames"]) < 10 or d["frames"][-1]["t"] - d["frames"][0]["t"] > 15000:
            continue
        out.append((os.path.basename(f), d))
    return out


class Prof:
    """Wall-clock totals of named calls (wrapped methods), per utterance."""
    def __init__(self):
        self.t = defaultdict(float)

    def wrap(self, obj, attr, name):
        fn = getattr(obj, attr)
        def w(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.t[name] += time.perf_counter() - t
        setattr(obj, attr, w)


def view(r, out):
    """Everything the user sees or hears from a result: words, statuses, calibrated p (6 dp), times, top-3, sentence, face emotion."""
    f = out.get("face") or {}
    return dict(sentence=out.get("sentence"), emotion=[f.get("emotion"), f.get("intensity")],
                segs=[[s["nearest"], s["status"], round(float(s.get("p_correct", 0)), 6), s.get("t0"), s.get("t1"),
                       [c["word"] for c in s["candidates"][:3]], round(float(np.sum(s["emb"])), 4) if "emb" in s else None] for s in r["segments"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["save", "check", "time"])
    ap.add_argument("path")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--llm", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "webapp" / "api"))
    os.environ.setdefault("THAISLM_SAVE_REQUESTS", "")                  # never write into cache/live_requests
    from modules.pipeline import SignPipeline
    try:
        import app as api                                               # the service's own result formatting (_public)
        public = api._public
    except ImportError:                                                 # a host env without fastapi: the fields view() reads are the same
        public = lambda r: dict(sentence=r.get("sentence"), face=r.get("face") or {})      # noqa: E731
    p = SignPipeline(MODEL, backend="onnx", device=os.environ.get("ORT_DEVICE", "cpu"), vocab="conversation", use_llm=bool(a.llm))
    pr = Prof()
    be = p.be
    pr.wrap(be, "_run", "encoder_run"); pr.wrap(be, "tag", "tagger_run")
    if getattr(be, "gate_tag", None):
        pr.wrap(be, "gate_tag", "gate_run")
    if p.span is not None:
        pr.wrap(p, "span", "span_head")
    if getattr(p, "lm", None) is not None:
        pr.wrap(p.lm, "spans", "lmenc_spans")
    names = list(json.load(open(a.path, encoding="utf-8"))["out"].keys()) if a.mode != "save" else None
    U = utterances(a.n, names)
    rng = np.random.RandomState(0)                                       # warm-up exactly like sign-api startup
    from modules.parts import prep
    be.embed([prep(rng.uniform(0.3, 0.7, (30, 133, 2)).astype(np.float32), np.ones((30, 133), np.float32))])
    T = 200; kpi = rng.uniform(0.3, 0.7, (T, 133, 2)).astype(np.float32); sc = np.ones((T, 133), np.float32)
    prob, H = p._tag(kpi, sc, np.ones(T, bool)); p._spot(kpi, sc, prob, np.ones(T, bool), H)
    res, rows = {}, []
    for name, d in U:
        t0 = d["frames"][0]["t"]
        frames = [{**f, "t": f["t"] - t0} for f in d["frames"]]
        best = None
        for r_ in range(a.reps):
            pr.t.clear()
            t = time.perf_counter()
            raw = p.landmarks_from_browser(frames, (d["height"], d["width"]))
            r = p.run_landmarks(raw, title="camera", face_baseline=d.get("face_baseline"), user_bank=[],
                                alphabet=d.get("alphabet", "en") if d.get("alphabet", "en") in ("en", "th", "both", "off") else "off")
            wall = (time.perf_counter() - t) * 1000
            out = public(r)
            row = dict(name=name, dur_s=(frames[-1]["t"]) / 1000, n_frames=len(frames), wall_ms=wall,
                       **{k: v for k, v in r["timings_ms"].items() if k.endswith("_ms")}, **{f"{k}_ms": v * 1000 for k, v in pr.t.items()})
            best = row if best is None or wall < best["wall_ms"] else best
            v = json.loads(json.dumps(view(r, out), default=float))
            if r_ == 0:
                res[name] = v
            elif v != res[name]:
                print("NON-DETERMINISTIC", name)
        rows.append(best)
    med = lambda k: float(np.median([r.get(k, 0) for r in rows]))      # noqa: E731
    keys = ["wall_ms", "schema_ms", "tagger_ms", "spotting_ms", "face_ms", "language_ms", "encoder_run_ms", "tagger_run_ms", "gate_run_ms", "span_head_ms", "lmenc_spans_ms"]
    summary = {k: round(med(k), 1) for k in keys}
    summary["p90_wall_ms"] = round(float(np.percentile([r["wall_ms"] for r in rows], 90)), 1)
    print(f"{len(rows)} utterances (dur p50 {np.median([r['dur_s'] for r in rows]):.1f}s), best-of-{a.reps} p50:", summary, flush=True)
    if a.mode == "save":
        json.dump(dict(out=res, rows=rows, summary=summary), open(a.path, "w", encoding="utf-8"), ensure_ascii=False)
    else:
        gold = json.load(open(a.path, encoding="utf-8"))["out"]
        nd = 0
        for k, v in res.items():
            if v != gold[k]:
                nd += 1; print("DIFF", k, "\n  new ", v, "\n  gold", gold[k])
        print(f"checked {len(res)} utterances: {nd} differences")
        if a.mode == "time" and len(sys.argv) > 3:
            pass
    rp = Path(a.path).with_suffix(".rows.json") if a.mode == "save" else Path(a.path).with_name(Path(a.path).stem + "_check.rows.json")
    json.dump(dict(rows=rows, summary=summary), open(rp, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
