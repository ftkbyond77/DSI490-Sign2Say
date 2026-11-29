"""Phase-4 latency · end-to-end benchmark of the RUNNING docker stack (gateway :8080), the calls the web makes for one live utterance:

  POST /api/v1/translate/stream  (the early request, same body as the end-of-sentence one)  → result
  the text the screen shows at the web filter (P >= 0.8; lower words = "…") → POST /tts/v1/speak (voice, face emotion) → WAV

Live-mode timeline after the hands go down (web/lib/useSignEngine.ts; v12 rules): the request can leave at tail = 0.8 s (it needs the frames
up to lastUp + 0.8 s), the end-of-sentence wait is 1.5 s (default), so
  text on screen  = max(1.5, 0.8 + translate round trip)
  voice starts    = 0.8 + translate round trip + speak round trip         (the web prefetches the audio as soon as the early result is in)
Each utterance is sent once (the TTS cache of the service is not cleared: repeated sentences hit it, as in real use; cache-miss rows are
reported separately). Saves rows + the result view (words / status / p / sentence) so two stacks can be compared.

  python scripts/latency_opt/e2e_bench.py out.json [--n 40] [--url http://127.0.0.1:8080] [--idle 0]
"""
import argparse, gzip, glob, json, os, sys, time
from pathlib import Path

import httpx, numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8")
TAIL_S, END_S, MIN_P = 0.8, 1.5, 0.8


def utterances(n_live):
    src = sorted(glob.glob(str(ROOT / "cache" / "replay_src" / "*.json.gz")))
    live = sorted(glob.glob(str(ROOT / "cache" / "live_requests" / "*.json.gz")))
    for f in src + live[::max(1, len(live) // n_live)][:n_live]:
        d = json.load(gzip.open(f, "rt", encoding="utf-8"))
        if len(d["frames"]) < 10 or d["frames"][-1]["t"] - d["frames"][0]["t"] > 15000:
            continue
        yield os.path.basename(f), d


def shown_text(r):
    """web/lib/shown.ts shownText(r, 0.8) + sayable(): an unsure sign shown is said as "[?]" (a pause); else the sentence."""
    shows = lambda x: x["status"] == "accepted" or x["p"] >= MIN_P       # noqa: E731
    signs = [x for x in r.get("segments", []) if x["status"] != "transition"]
    if any(x["status"] != "accepted" and shows(x) for x in signs):
        t = " ".join(x["word"] if shows(x) else "[?]" for x in signs)
    else:
        t = r.get("sentence") or (r.get("language") or {}).get("tentative_sentence_th") or ""
    return t if t.replace("[?]", "").replace("…", "").strip() else ""


def face_crops(d, name):
    """The web's face branch input (lib: one 48x48 + 96x96 gray crop of the face box every ~180 ms): no pictures are ever saved, so the pixels
    are synthetic (seeded by the utterance name: the same crops for every stack), the face points are the real ones of the recording."""
    import base64, zlib
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    out, last = [], -1e9
    t0 = d["frames"][0]["t"]
    for f in d["frames"]:
        if f["t"] - last < 180 or len(f.get("face") or []) != 68:
            continue
        last = f["t"]
        g = rng.integers(60, 200, 2304, dtype=np.uint8); g96 = rng.integers(60, 200, 9216, dtype=np.uint8)
        pts = [v for p in f["face"] for v in (p[0] * d["width"], p[1] * d["height"])]
        out.append(dict(t=f["t"] - t0, g=base64.b64encode(g.tobytes()).decode(), g96=base64.b64encode(g96.tobytes()).decode(), side=120.0, occ=0.0, pts=pts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--idle", type=float, default=0.0, help="seconds of idle before each utterance (a person signs, then waits)")
    ap.add_argument("--voice", default="male")
    ap.add_argument("--crops", type=int, default=1, help="1: add face crops like the web (one per ~180 ms, synthetic pixels seeded per utterance, real face points)")
    ap.add_argument("--face-live", type=int, default=1, help="1: before the request, send the crops to /v1/face like the live display does (not timed)")
    ap.add_argument("--warm", type=int, default=1, help="1: POST /tts/v1/warm when the translate request leaves (what the web does since phase 4)")
    a = ap.parse_args()
    C = httpx.Client(timeout=120)                          # one connection, like a browser
    C.post(a.url + "/tts/v1/speak", json=dict(text="สวัสดี", voice=a.voice))
    rows, seen = [], set()
    for name, d in utterances(a.n):
        if a.idle:
            time.sleep(a.idle)
        t0 = d["frames"][0]["t"]
        body = dict(frames=[{**f, "t": f["t"] - t0} for f in d["frames"]], width=d["width"], height=d["height"], vocab=d.get("vocab", "conversation"),
                    llm=True, speak=True, speak_min_p=MIN_P, voice=a.voice, user_bank=[], alphabet=d.get("alphabet", "en"))
        if a.crops:
            body["face_crops"] = face_crops(d, name)
            if a.face_live:                     # the web's live expression calls while the person signs (≤ 12 crops each; the last ~1 s is not sent yet)
                fc, st = body["face_crops"], None
                for i in range(0, max(0, len(fc) - 5), 12):
                    j = C.post(a.url + "/api/v1/face", json=dict(crops=fc[i:min(i + 12, len(fc) - 5)], state=st)).json(); st = j.get("state")
        t = time.perf_counter()
        if a.warm:
            import threading
            threading.Thread(target=lambda: httpx.post(a.url + "/tts/v1/warm", timeout=10), daemon=True).start()
        r = None
        with C.stream("POST", a.url + "/api/v1/translate/stream", json=body) as resp:
            last = ""
            for line in resp.iter_lines():
                last = line or last
                if line.strip() and resp.status_code == 200:
                    m = json.loads(line)
                    if "result" in m:
                        r = m["result"]
            if resp.status_code != 200:
                print("  skipped", name, resp.status_code, last[:200], flush=True)
        tr = time.perf_counter() - t
        if r is None:
            continue
        text = shown_text(r)
        sp, miss = None, None
        if text:
            emo, inten = r.get("speak_emotion"), r.get("speak_intensity")       # the server's voice affect (TTS_DEFER=1: fields only, the web fetches the audio)
            body = dict(text=text, voice=a.voice)
            if emo:
                body.update(emotion=emo, intensity=inten if inten is not None else 0.5)
            t = time.perf_counter()
            resp = C.post(a.url + "/tts/v1/speak", json=body)
            sp = time.perf_counter() - t
            miss = (text, emo) not in seen; seen.add((text, emo))      # first time this sentence is said in this run = a TTS cache miss
        rows.append(dict(name=name, dur_s=d["frames"][-1]["t"] / 1000 - t0 / 1000, translate_s=tr, server_ms=(r.get("timings_ms") or {}).get("total_ms"),
                         speak_s=sp, tts_miss=miss, text=text, text_on_screen_s=max(END_S, TAIL_S + tr),
                         voice_s=TAIL_S + tr + sp if sp is not None else None,
                         view=dict(sentence=r.get("sentence"), segs=[(s["word"], s["status"], s["p"]) for s in r.get("segments", [])],
                                   speak=[r.get("speak_text"), r.get("speak_emotion"), r.get("speak_intensity")],
                                   face_fer=[((r.get("face_fer") or {}).get("summary") or {}).get(k) for k in ("expression", "confidence", "valid_frac")])))
        print(f"{len(rows):3d} {name} dur {rows[-1]['dur_s']:.1f}s translate {tr*1000:.0f} ms speak {sp*1000 if sp else 0:.0f} ms  '{text}'", flush=True)
    q = lambda k, rs=rows: (np.percentile([r[k] for r in rs if r[k] is not None], [50, 90]).round(3).tolist() if any(r[k] is not None for r in rs) else None)  # noqa: E731
    miss = [r for r in rows if r["tts_miss"]]
    summ = dict(n=len(rows), translate_s=q("translate_s"), server_ms=q("server_ms"), speak_s=q("speak_s"), speak_miss_s=q("speak_s", miss),
                text_on_screen_s=q("text_on_screen_s"), voice_s=q("voice_s"), voice_miss_s=q("voice_s", miss), n_spoken=sum(r["speak_s"] is not None for r in rows),
                health=C.get(a.url + "/tts/v1/health").json())
    print(json.dumps({k: v for k, v in summ.items() if k != "health"}))
    Path(a.out).write_text(json.dumps(dict(summary=summ, rows=rows), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
