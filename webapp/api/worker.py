"""ThaiSLM sign-api inference worker — one warm Python process behind the Go front door (webapp/api/go, SIGN_FRONT=go).

It imports the UNCHANGED service module (app.py): every model call, rule and result field is the old code. The Go front door has already
parsed + validated the request and packed the landmarks into binary tensors (bit-identical to modules.mediapipe_pose.from_browser).
  * Unix socket WORKER_SOCK — the hot paths: translate (+ NDJSON progress), face (live overlay), video (a temp file path), live (WebSocket session)
  * uvicorn on 127.0.0.1:WORKER_HTTP_PORT — the same FastAPI app for every other route (health, info, vocab, capture), proxied by Go
Wire format: frames of [1 byte kind][uint32 LE length][payload]; J = JSON header, B = binary blob, P = progress JSON, R = result JSON,
E = error JSON, F = live frame (binary), C = live control JSON, U = live update JSON.
"""
import json
import os
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as svc  # noqa: E402  (the service module: pipe(), face_branch(), _public, _attach_* …)
from fastapi import HTTPException  # noqa: E402

SOCK = os.environ.get("WORKER_SOCK", "/tmp/sign-worker-0.sock")
EXT_BUSY = [0]        # whole-utterance requests running in ANY worker (sent by the front door): live streams defer their steps, as before


def busy():
    return svc._busy() or EXT_BUSY[0] > 0


def send(conn, kind, payload):
    if isinstance(payload, str):
        payload = payload.encode()
    conn.sendall(kind + struct.pack("<I", len(payload)) + payload)


def recv_exact(conn, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = conn.recv_into(view[got:], min(n - got, 1 << 20))
        if not k:
            raise EOFError
        got += k
    return bytes(buf)


def recv(conn):
    h = recv_exact(conn, 5)
    n = struct.unpack("<I", h[1:])[0]
    return h[:1], (recv_exact(conn, n) if n else b"")


def raw_from_arrays(T, blob, hw, off=0):
    """The packed tensors → exactly the dict modules.mediapipe_pose.from_browser builds (same dtypes, same post-steps)."""
    def take(dtype, shape):
        nonlocal off
        n = int(np.prod(shape))
        a = np.frombuffer(blob, dtype, count=n, offset=off).reshape(shape).copy()
        off += n * np.dtype(dtype).itemsize
        return a
    t = take(np.float64, (T,))                       # seconds: the front door did float(t) / 1000.0
    pose = take(np.float32, (T, 33, 4)); lh = take(np.float32, (T, 21, 3)); rh = take(np.float32, (T, 21, 3))
    face = take(np.float32, (T, 68, 2)); bs = take(np.float32, (T, 52)); filled = take(np.uint8, (T, 2)).astype(bool)
    pose[pose[..., 3] == 0, 3] = np.where(np.abs(pose[pose[..., 3] == 0, :2]).sum(-1) > 0, 1.0, 0.0)
    t = t - t[0] if T else t
    raw = dict(t=t, hw=np.array(hw, np.int32), pose=pose, lh=lh, rh=rh, face=face, bs=bs,
               src_fps=np.float32(T / max(t[-1], 1e-3) if T > 1 else 25), filled=filled)
    return raw, off


def crops_from(meta, blob, off):
    """Face crops the front door already base64-decoded and size-checked → the dicts app._crops builds."""
    out = []
    for c in meta or []:
        d = dict(t=c["t"] / 1000.0, g=blob[off:off + 2304], side_px=c.get("side"), occluded=c.get("occ", 0.0))
        off += 2304
        if c.get("has96"):
            d["g96"] = blob[off:off + 9216]; off += 9216
        if c.get("pts") is not None:
            d["pts"] = c["pts"]
        out.append(d)
    return out, off


def _save_later(body, out, hand_canonicalization, hand_gap_s):
    """app._save_request with the request re-read from its raw body on the save thread (off the response path; same file, same content)."""
    if not svc.SAVE_DIR or not body:
        return
    def job():
        try:
            req = svc.TranslateRequest.model_validate_json(body)
            svc.save_request(svc.SAVE_DIR, req, out, hand_canonicalization, hand_gap_s)
        except Exception:  # noqa: BLE001  (diagnosis must never break a request)
            pass
    if svc._SAVE_POOL is None:                       # the old path's background save thread (one, shared)
        from concurrent.futures import ThreadPoolExecutor
        svc._SAVE_POOL = ThreadPoolExecutor(1, thread_name_prefix="save")
    svc._SAVE_POOL.submit(job)


def translate(h, blobs, say):
    """app._frames_job / _frames_job_inner with the landmarks already unpacked (same calls in the same order)."""
    with svc._ACTIVE_LOCK:
        svc._ACTIVE[0] += 1
    try:
        t = time.perf_counter()
        p = svc.pipe(h["vocab"], h["llm"])
        raw, off = raw_from_arrays(h["T"], blobs[0], (h["height"], h["width"]))
        crops, _ = crops_from(h.get("crops"), blobs[0], off)
        face_job = svc._start_face_fer(crops)
        ub = [(m["word"], v) for m in (h.get("user_bank") or [])[:600] if (v := svc._b64_to_vec(m["z"])) is not None]
        al = h.get("alphabet", "en")
        r = p.run_landmarks(raw, title="camera", progress=lambda st, f: say(st, svc.STAGE_P.get(st, f)), face_question=h.get("face_question", False),
                            face_baseline=h.get("face_baseline"), user_bank=ub, alphabet=al if al in ("en", "th", "both", "off") else "off",
                            spell_only=h.get("spell_only", False))
        out = svc._public(r)
        svc._attach_face_fer(out, crops, face_job)
        if h.get("speak"):
            svc._attach_speech(out, h.get("speak_min_p", 0.8), h.get("voice", "male"), say)
        out["timings_ms"]["total_ms"] = round((time.perf_counter() - t) * 1000, 1)
        _save_later(blobs[1] if len(blobs) > 1 else None, out, r.get("hand_canonicalization"), float(p.spot_all.get("hand_gap_s", 0.2)))
        return out
    finally:
        with svc._ACTIVE_LOCK:
            svc._ACTIVE[0] -= 1


def face(h, blobs):
    crops, _ = crops_from(h.get("crops"), blobs[0] if blobs else b"", 0)
    res = svc._face_call("live", crops, h.get("state"), timeout=1.5)
    if res is None:
        return dict(ok=False, error="face branch unavailable", frames=[], smoothed=dict(expression="unknown", confidence=0.0, probs=None, valid=False),
                    state=h.get("state"))
    if svc.FACE_DEBUG_DIR and crops:
        svc._face_debug(crops, res)
    return res


def video(h, say):
    try:
        return svc._video_job(h["path"], h.get("name"), h.get("vocab", "conversation"), h.get("llm", True), h.get("speak", False),
                              h.get("face_question", False), say, h.get("speak_min_p", 0.8), h.get("voice", "male"), h.get("alphabet", "en"),
                              h.get("spell_only", False))
    finally:
        try:
            os.unlink(h["path"])
        except OSError:
            pass


def live(conn, h):
    """app.live, frame for frame (same LiveStream, same settings, same change messages); frames arrive as packed tensors."""
    from modules.stream import KEYS, LiveStream
    hw = tuple(int(x) for x in h["hw"])
    EXT_BUSY[0] = int(h.get("busy") or 0)
    p = svc.pipe(h.get("vocab", "conversation"), llm=False)
    cfg = {**dict(step_s=0.5, lookahead_s=0.8, stable_n=1), **(p.spot_all.get("stream") or {})}
    stream = LiveStream(p, hw, alphabet=h["alphabet"] if "alphabet" in h else p.spot_all.get("alphabet", "en"), defer=busy, **cfg)
    sent, last = 0, None

    def changes(final=False):
        nonlocal sent, last
        conf, part = stream.confirmed, [dict(word=x["word"], status=x["status"], p=x["p"]) for x in stream.partial_segments]
        if len(conf) == sent and part == last and not final:
            return None
        new = [dict(word=c["word"], status=c["status"], t0=round(c["t0"], 2), t1=round(c["t1"], 2), latency=round(c["latency"], 2), p=round(float(c["p"]), 3))
               for c in conf[sent:]]
        sent, last = len(conf), part
        return dict(partial=[] if final else part, confirmed=new, final=final)
    try:
        while True:
            kind, body = recv(conn)
            if kind == b"C":
                m = json.loads(body)
                if m.get("end"):
                    break
                if "pause" in m:
                    stream.paused = bool(m["pause"])
                if "busy" in m:
                    EXT_BUSY[0] = int(m["busy"])
                continue
            raw, _ = raw_from_arrays(1, body, hw)
            stream.add({k: raw[k][0] for k in KEYS}, float(np.frombuffer(body, np.float64, 1)[0]))
            ch = changes()
            if ch:
                send(conn, b"U", json.dumps(ch, ensure_ascii=False, separators=(",", ":")))
        stream.close(flush=not (busy() or stream.paused))
        send(conn, b"U", json.dumps(changes(final=True), ensure_ascii=False, separators=(",", ":")))
    except (EOFError, ConnectionError, OSError):
        stream.close(flush=False)


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        conn = self.request
        try:
            _, hb = recv(conn)
            h = json.loads(hb)
            op = h["op"]
            if op == "live":
                return live(conn, h)
            blobs = [recv(conn)[1] for _ in range(int(h.get("blobs") or 0))]
            lock = threading.Lock()

            def say(stage, p):
                if h.get("stream"):
                    with lock:
                        send(conn, b"P", json.dumps(dict(stage=stage, p=round(float(p), 3))))
            if op == "translate":
                out = translate(h, blobs, say)
            elif op == "face":
                out = face(h, blobs)
            elif op == "video":
                out = video(h, say)
            else:
                raise HTTPException(400, f"unknown op {op}")
            # the old endpoints' encodings: NDJSON lines = json.dumps(…, ensure_ascii=False); plain JSON responses = compact
            body = json.dumps(out, ensure_ascii=False) if h.get("stream") else json.dumps(out, ensure_ascii=False, separators=(",", ":"))
            with lock:
                send(conn, b"R", body)
        except HTTPException as e:
            send(conn, b"E", json.dumps(dict(error=e.detail, status=e.status_code), ensure_ascii=False, default=str))
        except (EOFError, ConnectionError, BrokenPipeError):
            pass
        except Exception as e:  # noqa: BLE001
            try:
                send(conn, b"E", json.dumps(dict(error=f"{type(e).__name__}: {e}", status=500), ensure_ascii=False))
            except OSError:
                pass


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def main():
    if os.path.exists(SOCK):
        os.unlink(SOCK)
    srv = Server(SOCK, Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="worker-socket").start()
    import uvicorn       # start-up (model load + warm-up) runs in uvicorn's startup event; the front door routes here once /health/ready answers
    uvicorn.run(svc.app, host="127.0.0.1", port=int(os.environ.get("WORKER_HTTP_PORT", "8100")), workers=1, log_level="warning")


if __name__ == "__main__":
    main()
