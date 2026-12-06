"""Go front door · parity + latency harness against the RUNNING stack (gateway :8080). Run it once per front door, then compare:

  THAISLM_SAVE_REQUESTS= SIGN_FRONT=python docker compose up -d sign-api ; python scripts/latency_opt/go_front_check.py run old.json
  THAISLM_SAVE_REQUESTS= SIGN_FRONT=go     docker compose up -d sign-api ; python scripts/latency_opt/go_front_check.py run go.json
  python scripts/latency_opt/go_front_check.py compare old.json go.json        # must print 0 differences for translate / stream / face

Per utterance (cache/replay_src + a sample of cache/live_requests, as e2e_bench): /api/v1/face calls (the live overlay), /api/v1/translate,
/api/v1/translate/stream (the web's call), and every Nth utterance a /api/v1/live WebSocket replay at the camera's own pace. The FULL
results are saved (only timing fields removed). Live partial words depend on timing (they differ run to run on the old server too), so the
live check is at the input level (scripts: the front door's tensors = from_browser, see `tensors`)."""
import argparse, asyncio, json, sys, time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import e2e_bench as eb  # noqa: E402


def strip(r):
    r = json.loads(json.dumps(r))
    if isinstance(r, dict):
        r.pop("timings_ms", None)
        if isinstance(r.get("face_fer"), dict):
            r["face_fer"].pop("latency_ms", None)
    return r


async def ws_replay(url, d):
    import websockets
    t0, msgs = d["frames"][0]["t"], []
    async with websockets.connect(url.replace("http", "ws") + "/api/v1/live", max_size=None) as ws:
        await ws.send(json.dumps(dict(hw=[d["height"], d["width"]], vocab=d.get("vocab", "conversation"), alphabet=d.get("alphabet", "en"))))

        async def reader():
            async for m in ws:
                msgs.append(json.loads(m))
        rt = asyncio.create_task(reader())
        w0 = time.perf_counter()
        for f in d["frames"]:
            lag = (f["t"] - t0) / 1000 - (time.perf_counter() - w0)
            if lag > 0:
                await asyncio.sleep(lag)
            await ws.send(json.dumps({**f, "t": f["t"] - t0}))
        t = time.perf_counter()
        await ws.send(json.dumps(dict(end=True)))
        await rt
    return msgs, time.perf_counter() - t


def run(a):
    C = httpx.Client(timeout=180)
    res = {}
    for name, d in eb.utterances(a.n):
        t0 = d["frames"][0]["t"]
        body = dict(frames=[{**f, "t": f["t"] - t0} for f in d["frames"]], width=d["width"], height=d["height"], vocab=d.get("vocab", "conversation"),
                    llm=True, speak=True, speak_min_p=0.8, voice="male", user_bank=[], alphabet=d.get("alphabet", "en"), face_crops=eb.face_crops(d, name))
        fc, st, faces, fw = body["face_crops"], None, [], []
        for i in range(0, max(0, len(fc) - 5), 12):
            t = time.perf_counter()
            j = C.post(a.url + "/api/v1/face", json=dict(crops=fc[i:min(i + 12, len(fc) - 5)], state=st)).json()
            fw.append(time.perf_counter() - t); st = j.get("state"); faces.append(j)
        raw = json.dumps(body).encode()
        t = time.perf_counter()
        r1 = C.post(a.url + "/api/v1/translate", content=raw, headers={"content-type": "application/json"})
        w1 = time.perf_counter() - t
        t, lines = time.perf_counter(), []
        with C.stream("POST", a.url + "/api/v1/translate/stream", content=raw, headers={"content-type": "application/json"}) as resp:
            for line in resp.iter_lines():
                if line.strip():
                    lines.append(json.loads(line))
        w2 = time.perf_counter() - t
        r2 = next((m["result"] for m in lines if "result" in m), None)
        row = dict(bytes=len(raw), translate=strip(r1.json()), status=r1.status_code, stream=strip(r2), stages=[m.get("stage") for m in lines if "stage" in m],
                   face=faces, wall_translate=w1, wall_stream=w2, face_walls=fw, server_ms=(r1.json().get("timings_ms") or {}) if r1.status_code == 200 else None)
        if a.ws and len(res) % a.ws == 0:
            msgs, fin = asyncio.run(ws_replay(a.url, d))
            row["ws"], row["ws_final_s"] = msgs, fin
        res[name] = row
        print(f"{len(res):3d} {name} {len(raw) / 1e6:.2f} MB  translate {w1 * 1000:.0f} ms  stream {w2 * 1000:.0f} ms", flush=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


def compare(a):
    A, B = (json.load(open(p, encoding="utf-8")) for p in (a.old, a.new))
    keys = ["status", "translate", "stream", "stages", "face"]
    nd = {k: 0 for k in keys}
    for n in A:
        for k in keys:
            if A[n].get(k) != B.get(n, {}).get(k):
                nd[k] += 1
                print("DIFF", n, k)
    ws = [n for n in A if "ws" in A[n] and "ws" in B.get(n, {})]
    fin = lambda R, n: [c["word"] for m in R[n]["ws"] for c in m.get("confirmed", [])]  # noqa: E731
    print(f"{len(A)} utterances · differences: {nd} · live sessions with the same confirmed words: {sum(fin(A, n) == fin(B, n) for n in ws)}/{len(ws)} (timing-dependent)")
    for k in ("wall_translate", "wall_stream", "ws_final_s"):
        o = np.array([A[n][k] for n in A if k in A[n] and k in B.get(n, {})]); g = np.array([B[n][k] for n in A if k in A[n] and k in B.get(n, {})])
        if len(o):
            print(f"{k}: old p50/p90 {np.percentile(o, [50, 90]).round(3)}  new {np.percentile(g, [50, 90]).round(3)}  paired median {np.median(g - o) * 1000:+.1f} ms")
    fo = [x for n in A for x in A[n]["face_walls"]]; fg = [x for n in B for x in B[n]["face_walls"]]
    print(f"/v1/face: old p50/p90 {np.percentile(fo, [50, 90]).round(3)}  new {np.percentile(fg, [50, 90]).round(3)}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("out"); r.add_argument("--n", type=int, default=40); r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--ws", type=int, default=3, help="live WebSocket replay every Nth utterance (0 = off)")
    c = sp.add_parser("compare"); c.add_argument("old"); c.add_argument("new")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
