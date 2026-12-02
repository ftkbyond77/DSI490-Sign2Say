"""Mobile v2 benchmark (prompt/phase4-mobile/m-prompt1.md): the OLD mobile path (upload the clip → server MediaPipe → sign) against the NEW one
(on-device MediaPipe in the app → landmarks → the same sign pipeline), on the same labelled clips, against the running stack (gateway :8080).

  python scripts/latency_opt/mobile_bench.py old  out_old.json   [--url http://127.0.0.1:8080] [--rounds 1]
  python scripts/latency_opt/mobile_bench.py device DIR --tag T [--modes upload,manual,live] [--delegate auto] [--max-fps 0]
                                         runs the app's benchmark page on the connected device / emulator (adb; clips already pushed to
                                         files/bench/in), waits, pulls files/bench/out → DIR (landmarks <name>_<T>.json + summary_<T>.json)
  python scripts/latency_opt/mobile_bench.py new  out_new.json   --lm DIR [--tag T]   DIR = landmarks the app extracted on the device
  python scripts/latency_opt/mobile_bench.py ref  DIR                            server-side landmarks of the same clips (inside the sign-api
                                                                                 container: the server's own MediaPipe 1.0.1) → DIR/<name>.json
  python scripts/latency_opt/mobile_bench.py parity DIR_DEVICE DIR_SERVER        landmark agreement (pose / hands / face, hand presence)
  python scripts/latency_opt/mobile_bench.py compare out_old.json out_new.json [--md table.md]

Requests use llm=0 (the language layer would call OpenAI: no cost, deterministic; words / statuses do not depend on it), speak=0 (the voice is
a separate call, unchanged). The landmark request is gzip-compressed exactly as the app sends it.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")


DT_NAMES = {"test1": "dt_test1", "ฉันปลอบเพื่อนร้องไห้": "dt_comfort_friend", "ฉันรักเพื่อน": "dt_love_friend", "พ่อดื่มน้ำ": "dt_dad_drinks",
            "ไปทานข้าวด้วยกันมั้ย": "dt_eat_together"}


def clips():
    """name → (path, reference glosses). data_test root sentences + the owner's iPhone clips (modules/lexicon refs)."""
    from modules.lexicon import DATA_TEST_REFS, IPHONE_TEST_REFS
    out = {}
    for k, ref in DATA_TEST_REFS.items():          # ASCII names (adb on Windows cannot push Thai file names): dt_<k's position>
        p = ROOT / "data_test" / f"{k}.mp4"
        if p.exists():
            out[DT_NAMES.get(k, k)] = (p, ref)
    for kind, d in IPHONE_TEST_REFS.items():
        for k, ref in d.items():
            hits = list((ROOT / "data_test" / "iphone_test").rglob(f"{k}.MOV"))
            if hits:
                out[f"{kind}_{k}"] = (hits[0], ref)
    return out


def words(r):
    return [s["word"] for s in r.get("segments", []) if s["status"] != "transition"]


def view(r):
    return dict(words=words(r), status=[s["status"] for s in r.get("segments", []) if s["status"] != "transition"],
                p=[s["p"] for s in r.get("segments", []) if s["status"] != "transition"], sentence=r.get("sentence"),
                face=((r.get("face_fer") or {}).get("summary") or {}).get("expression"),
                face_conf=((r.get("face_fer") or {}).get("summary") or {}).get("confidence"), timings=r.get("timings_ms"))


def wer(ref, hyp):
    d = np.arange(len(hyp) + 1)
    for i, a in enumerate(ref, 1):
        prev, d[0] = d.copy(), i
        for j, b in enumerate(hyp, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (a != b))
    return d[len(hyp)] / max(len(ref), 1)


def read_ndjson(resp):
    for line in resp.iter_lines():
        if not line.strip():
            continue
        m = json.loads(line)
        if "result" in m:
            return m["result"]
        if "error" in m:
            raise RuntimeError(m["error"])
    raise RuntimeError("stream ended")


Q = dict(vocab="conversation", llm="false", speak="false", face_question="false", alphabet="en", speak_min_p="0.8", voice="male")


def run_old(a):
    rows = []
    with httpx.Client(timeout=300) as c:
        for rnd in range(a.rounds):
            for name, (p, ref) in clips().items():
                data = p.read_bytes()
                t0 = time.perf_counter()
                with c.stream("POST", f"{a.url}/api/v1/translate/video/stream", params=Q,
                              files={"file": (p.name, data, "video/mp4")}) as r:
                    r.raise_for_status()
                    res = read_ndjson(r)
                ms = (time.perf_counter() - t0) * 1000
                v = view(res)
                rows.append(dict(name=name, round=rnd, ref=ref, wer=wer(ref, v["words"]), upload_bytes=len(data), wall_ms=round(ms, 1), **v))
                print(f"old {name:24s} {ms/1000:6.2f} s  mp {v['timings'].get('mediapipe_ms', 0)/1000:5.2f} s  {len(data)/1e6:5.2f} MB  wer {rows[-1]['wer']:.2f}  {' '.join(v['words'])}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def body_of(d):
    t0 = d["frames"][0]["t"] if d["frames"] else 0
    b = dict(frames=[{**f, "t": f["t"] - t0} for f in d["frames"]], width=d["width"], height=d["height"], vocab="conversation", llm=False,
             speak=False, speak_min_p=0.8, voice="male", face_question=False, alphabet="en")
    if d.get("crops"):
        b["face_crops"] = [{**c, "t": c["t"] - t0} for c in d["crops"]]
    return b


def run_new(a):
    rows = []
    ref = clips()
    with httpx.Client(timeout=300) as c:
        for rnd in range(a.rounds):
            for f in sorted(Path(a.lm).glob(f"*_{a.tag}.json" if a.tag else "*.json")):
                if f.name.startswith("summary"):
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                name = d.get("name") or f.stem
                raw = json.dumps(body_of(d), ensure_ascii=False, separators=(",", ":")).encode()
                gz = gzip.compress(raw, 6)
                t0 = time.perf_counter()
                with c.stream("POST", f"{a.url}/api/v1/translate/stream", content=gz,
                              headers={"content-type": "application/json", "content-encoding": "gzip"}) as r:
                    r.raise_for_status()
                    res = read_ndjson(r)
                ms = (time.perf_counter() - t0) * 1000
                v = view(res)
                rr = ref.get(name, (None, []))[1]
                rows.append(dict(name=name, round=rnd, ref=rr, wer=wer(rr, v["words"]), upload_bytes=len(gz), json_bytes=len(raw), wall_ms=round(ms, 1),
                                 extract_ms=d.get("extract_ms"), n_frames=len(d["frames"]), **v))
                print(f"new {name:24s} {ms/1000:6.2f} s  extract {(d.get('extract_ms') or 0)/1000:5.2f} s  {len(gz)/1e3:6.1f} kB (json {len(raw)/1e3:.0f} kB)  wer {rows[-1]['wer']:.2f}  {' '.join(v['words'])}")
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


REF_SCRIPT = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, "/app")
from modules.mediapipe_pose import extract, MESH68
from modules.face_fer import crops_from_video
import base64
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for p in sorted(src.iterdir()):
    raw = extract(str(p), fps=25.0)
    H, W = (int(x) for x in raw["hw"])
    r4 = lambda v: round(float(v), 4)
    fr = []
    for i in range(len(raw["t"])):
        pose = raw["pose"][i]; lh = raw["lh"][i]; rh = raw["rh"][i]; face = raw["face"][i]; bs = raw["bs"][i]
        fr.append(dict(t=round(float(raw["t"][i]) * 1000, 1),
                       pose=[[r4(v) for v in q] for q in pose] if abs(pose).sum() > 0 else [],
                       lh=[[r4(v) for v in q] for q in lh] if abs(lh).sum() > 0 else [],
                       rh=[[r4(v) for v in q] for q in rh] if abs(rh).sum() > 0 else [],
                       face=[[r4(v) for v in q] for q in face] if abs(face).sum() > 0 else [],
                       bs=[r4(v) for v in bs] if abs(bs).sum() > 0 else [],
                       fl=[int(x) for x in raw["filled"][i]]))
    crops = [dict(t=round(c["t"] * 1000, 1), g=base64.b64encode(c["g"]).decode(), g96=base64.b64encode(c["g96"]).decode() if c.get("g96") else None,
                  side=c["side_px"], occ=round(c["occluded"], 2)) for c in crops_from_video(str(p), raw, with96=True)]
    (out / (p.stem + ".json")).write_text(json.dumps(dict(name=p.stem, width=W, height=H, frames=fr, crops=crops)), encoding="utf-8")
    print(p.stem, len(fr), len(crops), flush=True)
'''


def run_ref(a):
    """Server landmarks of every clip, extracted INSIDE the sign-api container (its MediaPipe 1.0.1, recovery + fill as the video endpoint)."""
    import subprocess, tempfile, shutil
    out = Path(a.dir); out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "clips").mkdir()
        for name, (p, _) in clips().items():
            shutil.copy(p, td / "clips" / (name + p.suffix.lower()))     # ASCII names (DT_NAMES)
        (td / "ref.py").write_text(REF_SCRIPT, encoding="utf-8")
        cid = subprocess.check_output(["docker", "compose", "ps", "-q", "sign-api"], cwd=ROOT, text=True).strip()
        subprocess.check_call(["docker", "cp", str(td), f"{cid}:/tmp/mb"])
        env = [x for kv in (a.env or []) for x in ("-e", kv)]                   # e.g. THAISLM_HAND_RECOVERY=0 (diagnosis: the web / phone extractor)
        subprocess.check_call(["docker", "exec", *env, cid, "python", "/tmp/mb/ref.py", "/tmp/mb/clips", "/tmp/mb/out"])
        subprocess.check_call(["docker", "cp", f"{cid}:/tmp/mb/out/.", str(out)])
        subprocess.call(["docker", "exec", cid, "rm", "-rf", "/tmp/mb"])


def _arr(frames, key, n, d):
    a = np.full((len(frames), n, d), np.nan, np.float32)
    for i, f in enumerate(frames):
        v = f.get(key) or []
        if len(v) == n:
            a[i] = np.asarray(v, np.float32)[:, :d]
    return a


ADB = os.environ.get("ADB", str(Path(os.environ.get("ANDROID_HOME", r"C:/Android/Sdk")) / "platform-tools" / "adb"))
PKG = "com.thaislm.thaislm_mobile"
DEV = f"/sdcard/Android/data/{PKG}/files/bench"


def run_device(a):
    import subprocess, tempfile
    adb = lambda *x, **k: subprocess.run([ADB, *x], capture_output=True, text=True, **k)      # noqa: E731
    out = f"o_{a.tag}_{int(time.time())}"                        # a fresh folder made by adb (shell-owned): the app's files in it stay readable
    job = dict(modes=a.modes, tag=a.tag, delegate=a.delegate, maxFps=a.max_fps, out=out, serverRead=not a.camera_read, slow=a.slow, serverColors=a.server_colors)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(job, f)
    adb("shell", "mkdir", "-p", f"{DEV}/{out}")
    adb("shell", "chmod", "777", DEV, f"{DEV}/{out}")
    adb("push", f.name, f"{DEV}/run.json")
    adb("shell", "am", "force-stop", PKG)
    adb("shell", "monkey", "-p", PKG, "-c", "android.intent.category.LAUNCHER", "1")
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        if adb("shell", "ls", f"{DEV}/{out}/done_{a.tag}").returncode == 0:
            break
        time.sleep(5)
    else:
        print("timeout")
    Path(a.dir).mkdir(parents=True, exist_ok=True)
    adb("pull", f"{DEV}/{out}/.", a.dir)
    adb("shell", "am", "force-stop", PKG)
    print(f"device run {a.tag}: {time.time() - t0:.0f} s")


def run_parity(a):
    """Per clip: frames matched by time (≤ 20 ms); mean |Δ| of pose / hands / face points in pixels of the long side; hand presence agreement."""
    out = []
    for fd in sorted(Path(a.dev).glob(f"*_{a.tag}.json" if a.tag else "*.json")):
        if fd.name.startswith("summary"):
            continue
        D0 = json.loads(fd.read_text(encoding="utf-8"))
        fs = Path(a.srv) / f"{D0.get('name')}.json"
        if not fs.exists():
            continue
        D, S = json.loads(fd.read_text(encoding="utf-8")), json.loads(fs.read_text(encoding="utf-8"))
        td = np.array([f["t"] for f in D["frames"]]); ts = np.array([f["t"] for f in S["frames"]])
        td, ts = td - td[0], ts - ts[0]
        pairs = [(i, int(np.argmin(np.abs(ts - t)))) for i, t in enumerate(td)]
        pairs = [(i, j) for i, j in pairs if abs(ts[j] - td[i]) <= 20]
        L = max(D["width"], D["height"])
        row = dict(name=D.get("name") or fd.stem, frames_dev=len(td), frames_srv=len(ts), matched=len(pairs),
                   dev_size=[D["width"], D["height"]], srv_size=[S["width"], S["height"]])
        Fd, Fs = [D["frames"][i] for i, _ in pairs], [S["frames"][j] for _, j in pairs]
        for key, n, d in (("pose", 33, 2), ("lh", 21, 2), ("rh", 21, 2), ("face", 68, 2)):
            x, y = _arr(Fd, key, n, d), _arr(Fs, key, n, d)
            both = ~np.isnan(x[:, 0, 0]) & ~np.isnan(y[:, 0, 0])
            hd, hs = ~np.isnan(x[:, 0, 0]), ~np.isnan(y[:, 0, 0])
            row[f"{key}_present_dev"] = float(hd.mean()) if len(hd) else 0
            row[f"{key}_present_srv"] = float(hs.mean()) if len(hs) else 0
            row[f"{key}_agree"] = float((hd == hs).mean()) if len(hd) else 0
            dd = np.linalg.norm(x[both] - y[both], axis=-1) * L
            if key == "pose":                       # upper body (0-24) where both see the point (vis > 0.5): legs out of the frame are guesses
                vx, vy = _arr(Fd, "pose", 33, 4)[both][..., 3], _arr(Fs, "pose", 33, 4)[both][..., 3]
                dd = np.where((vx > 0.5) & (vy > 0.5), dd, np.nan)[:, :25]
            row[f"{key}_px"] = float(np.nanmean(dd)) if both.any() else None
        out.append(row)
        print(f"{row['name']:24s} n {len(pairs):4d}  pose {row['pose_px'] or 0:5.1f}px  lh {row['lh_px'] or 0:5.1f}px ({row['lh_present_dev']:.2f}/{row['lh_present_srv']:.2f})"
              f"  rh {row['rh_px'] or 0:5.1f}px ({row['rh_present_dev']:.2f}/{row['rh_present_srv']:.2f})  face {row['face_px'] or 0:5.1f}px")
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))] if v else float("nan")


def run_fps(a):
    """Frame-rate experiment (prompt §5): the server's landmarks of every clip, thinned to each rate on their timestamps (as a phone that
    reads fewer frames would deliver them), through the unchanged server → pooled WER and word agreement with the full-rate result."""
    ref = clips()
    res = {}
    with httpx.Client(timeout=300) as c:
        for fps in a.rates:
            words_, err, n, eff = {}, 0.0, 0, []
            for f in sorted(Path(a.lm).glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                ts = [fr["t"] for fr in d["frames"]]
                step = float(np.median(np.diff(ts))) if len(ts) > 1 else 40.0          # the source's own frame step (ms)
                keep, nxt = [], -1e9
                for fr in d["frames"]:                                                 # the server's sampling rule (extract): ≤ fps on the frame times
                    if fr["t"] + 1e-6 >= nxt:
                        keep.append(fr); nxt = fr["t"] + 1000.0 / fps - 0.25 * step
                eff.append(len(keep) * 1000.0 / max(ts[-1] - ts[0], 1) if len(ts) > 1 else 0)
                d = {**d, "frames": keep}
                gz = gzip.compress(json.dumps(body_of(d), separators=(",", ":")).encode())
                with c.stream("POST", f"{a.url}/api/v1/translate/stream", content=gz, headers={"content-type": "application/json", "content-encoding": "gzip"}) as r:
                    out = read_ndjson(r)
                w = words(out); rr = ref.get(d["name"], (None, []))[1]
                words_[d["name"]] = w; err += wer(rr, w) * len(rr); n += len(rr)
            res[fps] = dict(wer=err / max(n, 1), words=words_, effective_fps=float(np.median(eff)))
            base = res[a.rates[0]]["words"]
            same = sum(words_[k] == base.get(k) for k in words_)
            print(f"{fps:5.1f} fps (effective median {np.median(eff):4.1f})  pooled WER {err / max(n, 1):.3f}  same words as {a.rates[0]} fps: {same}/{len(words_)}")
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def run_summary(a):
    """Device rows (summary_<tag>.json: the engine's latency marks, ms on one clock) → p50 / p90 / p95 per mode, and the words per clip."""
    rows = []
    for f in a.files:
        rows += json.loads(Path(f).read_text(encoding="utf-8"))
    ref = clips()
    out = {}

    def stat(v):
        v = [x for x in v if x is not None]
        return dict(n=len(v), p50=pct(v, 50), p90=pct(v, 90), p95=pct(v, 95)) if v else dict(n=0)
    for mode in ("upload", "manual", "live"):
        R = [r for r in rows if r.get("mode") == mode]
        if not R:
            continue
        d = lambda r, a_, b_: (r[b_] - r[a_]) if r.get(a_) is not None and r.get(b_) is not None else None      # noqa: E731
        m = dict(n=len(R))
        if mode == "upload":
            m["extract_s"] = stat([(r.get("extract_ms") or 0) / 1000 for r in R if r.get("extract_ms")])
            m["file_to_text_s"] = stat([d(r, "fileStart", "result") / 1000 for r in R if d(r, "fileStart", "result") is not None])
            m["ms_per_frame"] = stat([r["extract_ms"] / r["n_frames"] for r in R if r.get("extract_ms") and r.get("n_frames")])
        if mode == "manual":
            m["stop_to_text_s"] = stat([d(r, "stop", "result") / 1000 for r in R if d(r, "stop", "result") is not None])
            m["stop_to_audio_s"] = stat([d(r, "stop", "audioStart") / 1000 for r in R if d(r, "stop", "audioStart") is not None])
        if mode == "live":
            m["handsdown_to_text_s"] = stat([d(r, "handsDown", "result") / 1000 for r in R if d(r, "handsDown", "result") is not None])
            m["handsdown_to_audio_s"] = stat([d(r, "handsDown", "audioStart") / 1000 for r in R if d(r, "handsDown", "audioStart") is not None])
            m["early_used"] = sum(1 for r in R if r.get("endUsesEarly") is not None)
        m["sent_kB"] = stat([r.get("sent_kB") for r in R]); m["json_kB"] = stat([r.get("json_kB") for r in R])
        m["server_total_s"] = stat([(r.get("server_total_ms") or 0) / 1000 for r in R if r.get("server_total_ms")])
        fps = [r.get("fps") for r in R if r.get("fps")]
        if fps:
            m["camera_fps"] = stat(fps); m["frame_ms"] = stat([r.get("frame_ms") for r in R if r.get("frame_ms")])
        words_ = {}
        for r in R:
            words_.setdefault(r["name"], []).append(r.get("words", ""))
        tok = err = 0
        for k, ws in words_.items():
            rr = ref.get(k, (None, []))[1]
            hyp = " ".join(w for w in ws if w).split()
            err += wer(rr, hyp) * len(rr); tok += len(rr)
        m["pooled_wer"] = err / max(tok, 1); m["words"] = words_
        out[mode] = m
        print(mode, json.dumps({k: v for k, v in m.items() if k != "words"}, ensure_ascii=False))
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def run_compare(a):
    O = json.loads(Path(a.old).read_text(encoding="utf-8")); N = json.loads(Path(a.new).read_text(encoding="utf-8"))
    o1 = {r["name"]: r for r in O if r["round"] == 0}; n1 = {r["name"]: r for r in N if r["round"] == 0}
    names = sorted(set(o1) & set(n1))
    same_w = sum(o1[k]["words"] == n1[k]["words"] for k in names)
    same_s = sum(o1[k]["status"] == n1[k]["status"] and o1[k]["words"] == n1[k]["words"] for k in names)
    same_f = sum(o1[k]["face"] == n1[k]["face"] for k in names)
    tot = lambda R, k: sum(len(R[x]["ref"]) * R[x]["wer"] for x in names) / max(sum(len(R[x]["ref"]) for x in names), 1)   # noqa: E731
    lines = ["| metric | old (video upload) | new (on-device landmarks) |", "|---|---:|---:|"]
    for lab, f in (("wall time to result, p50 (s)", lambda R: pct([r["wall_ms"] for r in R], 50) / 1000),
                   ("wall time to result, p90 (s)", lambda R: pct([r["wall_ms"] for r in R], 90) / 1000),
                   ("wall time to result, p95 (s)", lambda R: pct([r["wall_ms"] for r in R], 95) / 1000),
                   ("server MediaPipe p50 (s)", lambda R: pct([(r["timings"] or {}).get("mediapipe_ms", 0) for r in R], 50) / 1000),
                   ("server total p50 (s)", lambda R: pct([(r["timings"] or {}).get("total_ms", 0) for r in R], 50) / 1000),
                   ("upload size p50 (kB)", lambda R: pct([r["upload_bytes"] for r in R], 50) / 1000)):
        lines.append(f"| {lab} | {f(O):.2f} | {f(N):.2f} |")
    lines.append(f"| token WER (pooled, {len(names)} clips) | {tot(o1, 0):.3f} | {tot(n1, 0):.3f} |")
    lines.append(f"| clips with identical words | {len(names)} | {same_w} |")
    lines.append(f"| clips with identical words + statuses | {len(names)} | {same_s} |")
    lines.append(f"| clips with the same face_fer expression | {len(names)} | {same_f} |")
    print("\n".join(lines))
    for k in names:
        if o1[k]["words"] != n1[k]["words"]:
            print(f"  {k}: ref {' '.join(o1[k]['ref'])}\n     old {' '.join(o1[k]['words'])}  (wer {o1[k]['wer']:.2f})\n     new {' '.join(n1[k]['words'])}  (wer {n1[k]['wer']:.2f})")
    if a.md:
        Path(a.md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("old", "new"):
        p = sp.add_parser(c); p.add_argument("out"); p.add_argument("--url", default="http://127.0.0.1:8080"); p.add_argument("--rounds", type=int, default=1)
        if c == "new":
            p.add_argument("--lm", required=True); p.add_argument("--tag")
    p = sp.add_parser("ref"); p.add_argument("dir"); p.add_argument("--env", nargs="*")
    p = sp.add_parser("parity"); p.add_argument("dev"); p.add_argument("srv"); p.add_argument("--out"); p.add_argument("--tag")
    p = sp.add_parser("device"); p.add_argument("dir"); p.add_argument("--tag", required=True); p.add_argument("--modes", default="upload,manual,live")
    p.add_argument("--delegate", default="auto"); p.add_argument("--max-fps", type=int, default=0); p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--slow", type=float, default=1.0, help="replay time dilation (frames keep their timestamps): quality at full fps on a slow emulator")
    p.add_argument("--server-colors", action="store_true", help="replay: frames prepared as the server reads them (isolates the camera-mode logic from decoder colours)")
    p.add_argument("--camera-read", action="store_true", help="upload files with the camera path's rules (no hand recovery, fill pauses)")
    p = sp.add_parser("fps"); p.add_argument("lm"); p.add_argument("out"); p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--rates", type=float, nargs="+", default=[30, 25, 20, 15, 12.5, 10])
    p = sp.add_parser("summary"); p.add_argument("out"); p.add_argument("files", nargs="+")
    p = sp.add_parser("compare"); p.add_argument("old"); p.add_argument("new"); p.add_argument("--md")
    a = ap.parse_args()
    dict(old=run_old, new=run_new, ref=run_ref, parity=run_parity, compare=run_compare, device=run_device, fps=run_fps, summary=run_summary)[a.cmd](a)


if __name__ == "__main__":
    main()
