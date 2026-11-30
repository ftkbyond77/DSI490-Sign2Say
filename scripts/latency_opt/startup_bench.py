"""Phase-4 latency opt2 · cold start + first requests of the docker stack (gateway :8080), N rounds of `compose down` → `compose up -d`.

Per round: when each service answers (web, sign-api /v1/health, tts ready = /tts/v1/health 200), and the first requests a user makes:
  /api/v1/face (12 crops) as soon as sign-api answers (the TTS may still be starting next to it: that contention is part of the real start),
  then a second one, /api/v1/translate twice (one real utterance), and once the voice is ready /tts/v1/warm and /tts/v1/speak (new sentence).
The tts container log lines "tts state → …" (opt2) give the start-up stages.

  python scripts/latency_opt/startup_bench.py out.json [--rounds 3] [--files docker-compose.yml,extra.yml] [--fresh-volume 0]
"""
import argparse, gzip, glob, json, os, subprocess, sys, time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_bench import face_crops  # noqa: E402

SERVICES = ["gateway", "web", "sign-api", "tts"]


def compose(files, *args):
    cmd = ["docker", "compose"] + sum((["-f", f] for f in files), []) + list(args)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")


def one_utterance():
    f = sorted(glob.glob(str(ROOT / "cache" / "replay_src" / "*.json.gz")))[0]
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    t0 = d["frames"][0]["t"]
    body = dict(frames=[{**x, "t": x["t"] - t0} for x in d["frames"]], width=d["width"], height=d["height"], vocab="conversation", llm=True,
                speak=True, speak_min_p=0.8, voice="male", user_bank=[], alphabet="en")
    crops = face_crops(d, os.path.basename(f))
    return body, crops


def timed(fn):
    t = time.perf_counter()
    try:
        r = fn()
        return round((time.perf_counter() - t) * 1000), r.status_code
    except Exception as e:  # noqa: BLE001
        return round((time.perf_counter() - t) * 1000), str(e)[:60]


def round_(files, url, body, crops, timeout=300):
    compose(files, "down")
    C = httpx.Client(timeout=30)
    t0 = time.time()
    r = compose(files, "up", "-d", *SERVICES)
    up_s = time.time() - t0
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    res = dict(compose_up_s=round(up_s, 1), first={})
    seen_503 = None
    while time.time() - t0 < timeout:
        now = round(time.time() - t0, 2)
        if "web_s" not in res:
            try:
                if C.get(url + "/", timeout=2).status_code == 200:
                    res["web_s"] = now
            except Exception:  # noqa: BLE001
                pass
        if "sign_s" not in res:
            try:
                if C.get(url + "/api/v1/health", timeout=2).status_code == 200:
                    res["sign_s"] = round(time.time() - t0, 2)
                    # the user's first face calls / translate, right when sign-api is up (the voice may still be loading)
                    res["first"]["face1_ms"] = timed(lambda: C.post(url + "/api/v1/face", json=dict(crops=crops[:12])))
                    res["first"]["face2_ms"] = timed(lambda: C.post(url + "/api/v1/face", json=dict(crops=crops[12:24])))
                    res["first"]["translate1_ms"] = timed(lambda: C.post(url + "/api/v1/translate", json=body))
                    res["first"]["translate2_ms"] = timed(lambda: C.post(url + "/api/v1/translate", json=body))
            except Exception:  # noqa: BLE001
                pass
        if "tts_s" not in res:
            try:
                sc = C.get(url + "/tts/v1/health", timeout=2).status_code
                if sc == 503 and seen_503 is None:
                    seen_503 = now
                if sc == 200:
                    res["tts_s"] = round(time.time() - t0, 2)
                    res["tts_503_from_s"] = seen_503
                    res["first"]["tts_warm_ms"] = timed(lambda: C.post(url + "/tts/v1/warm"))
                    res["first"]["tts_speak1_ms"] = timed(lambda: C.post(url + "/tts/v1/speak", json=dict(text="วันนี้ฉันไปโรงเรียนกับเพื่อน", voice="male")))
                    res["first"]["tts_speak2_ms"] = timed(lambda: C.post(url + "/tts/v1/speak", json=dict(text="พรุ่งนี้พ่อจะไปทำงาน", voice="female", emotion="happy", intensity=0.5)))
            except Exception:  # noqa: BLE001
                pass
        if all(k in res for k in ("web_s", "sign_s", "tts_s")):
            break
        time.sleep(0.25)
    logs = compose(files, "logs", "--no-color", "tts").stdout
    res["tts_log"] = [ln.split("|", 1)[-1].strip()[:300] for ln in logs.splitlines()
                      if any(k in ln for k in ("tts state", "model cache", "reference conditioning", "MMS-TTS", "lean_import"))]
    slog = compose(files, "logs", "--no-color", "sign-api").stdout
    res["sign_log"] = [ln.split("|", 1)[-1].strip()[:300] for ln in slog.splitlines() if "model cache" in ln or "Application startup" in ln]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--files", default="docker-compose.yml")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--fresh-volume", type=int, default=0, help="1: delete the model-cache volume before round 1 (its first population)")
    a = ap.parse_args()
    files = a.files.split(",")
    body, crops = one_utterance()
    if a.fresh_volume:
        compose(files, "down")
        subprocess.run(["docker", "volume", "rm", "thaislm_model-cache"], capture_output=True)
    rounds = []
    for i in range(a.rounds):
        r = round_(files, a.url, body, crops)
        rounds.append(r)
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_log")}, ensure_ascii=False), flush=True)
        for ln in r["tts_log"] + r["sign_log"]:
            print("   ", ln)
    Path(a.out).write_text(json.dumps(rounds, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
