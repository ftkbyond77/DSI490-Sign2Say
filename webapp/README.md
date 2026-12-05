# ThaiSLM web demo — sign → Thai text → speech, in the browser

```bash
./start.sh          # every system (Windows: in Git Bash or WSL), from the repository root; then open http://localhost:8080
```

## Any machine: auto-detect

`start.sh` → `scripts/autodetect.py` (run in a throw-away `python:3.11-slim-bookworm` container, so it measures what the
containers really get — Docker Desktop's VM on macOS / Windows; no Python needed on the machine) → `docker-compose.override.yml` →
`docker compose up --build`. Compose merges that override by itself, so plain `docker compose up --build` keeps the detected setup.

| detected | result |
|---|---|
| `docker run --gpus all` works, x86-64 (Windows + WSL 2, Linux + nvidia-container-toolkit) | tts = CUDA image + 1 reserved GPU (speech v4 on the GPU) — the old default, config identical |
| no NVIDIA GPU (any Mac, Intel / AMD laptops, CPU servers), or ARM (Apple Silicon, Windows on ARM, Graviton) | tts = `webapp/tts/Dockerfile.cpu`: native on amd64 + arm64, the same MMS voice the GPU image falls back to without a GPU |
| CPUs (incl. a `--cpus` / cgroup quota) | `FACE_THREADS` (max 2), reverse-speech threads (max 4) scale down on small machines, never above the old values |
| memory | sign-api workers / ONNX threads already size themselves inside the container (`SIGN_WORKERS`, `ORT_THREADS` auto); the launcher warns when Docker's memory is too small and says where to raise it |
| disk, Git LFS pointers | warnings before a build that would fail / models that cannot load |

Options: `-d` and any `docker compose up` option · `--detect` (write the override only) · `--lan` (+ `docker-compose-override/lan-https.yml`) ·
`--native-tts` (tts runs natively, e.g. the v4 voice on the Mac CPU via `TTS-Lab/run_tts_native.sh`, ~20 s per new sentence) · `THAISLM_GPU=0|1` forces the GPU decision.
Your own values (shell / `.env`) always win over the detected ones. Delete `docker-compose.override.yml` for the portable defaults; by hand:
`docker compose -f docker-compose.yml -f docker-compose-override/gpu.yml up --build` (NVIDIA) or `… -f docker-compose-override/cpu.yml …` (force CPU).

## v8: one site for both directions (Figma “ThaiSLM v2”)

The sign → text app and the reverse part's text → sign page (before: a separate site on :8081) are one Next.js app now, on
http://localhost:8080:

| path | screen (Figma) | what it does |
|---|---|---|
| `/` | v2-D หน้าแรก | choose the direction (3 steps each) or the two-person room; วิธีใช้ |
| `/sign` | v2-C แอปเมนูข้าง | camera: โหมดสด / บันทึกเอง · latest + previous result (words, speech, face class) · tap a [?] word to teach it · ตั้งค่า (all the options below) |
| `/video` | แปลวิดีโอ | a video file: it plays with the landmark overlay while the same extractor as the camera reads it (≥ 15 frames per second of video; slower playback on a slow machine), then words + speech + face class; tap a word's stretch to replay it. Engine `lib/useVideoEngine.ts`; server extraction as the fallback for codecs the browser cannot play |
| `/sign/live` | v2-B กล้องเต็มจอ | live mode full screen, big caption, history, reply box → the avatar answers in a picture-in-picture |
| `/text` | v2-E ข้อความ → ภาษามือ | type or speak (Thai / English) → sign order (TSL grammar / Thai order) → 3D avatar with timeline, speed, characters; details: confidence, provenance, editor, .vrma |
| `/chat` | v2-A ห้องสนทนา | signer on the camera (teal bubbles, spoken) ⇄ the other person types / speaks (coral bubbles, signed by the avatar) |
| `/my-signs`, `/vocab` | side menu | personal sign memory · the readable vocabulary (tap a word → the avatar signs it) |
| `/classic` | — | the original v7 studio, every control on one page (debugging) |

The gateway routes `/t2s/*` → reverse-api `/api/*` and serves `/avatars/*`; `npm run dev` does the same through `next.config.mjs`
(`T2S_API`, default `http://localhost:8091`). The avatar code (`lib/t2s/avatar.ts`, `player.ts`) is the reverse part's, unchanged;
`lib/useSignEngine.ts` is the original studio's camera / live-mode logic as a hook, shared by `/sign`, `/sign/live` and `/chat`.
UI motion respects `prefers-reduced-motion`.

**Models behind the site (main, v9):** `sign-api` reads the forward model `models/model-v9` (Uni-Sign encoder + the Thai landmark
encoder as a second opinion, isotonic calibration, "enrolled" settings for personal signs) and the face emotion model
`models/face-model` (fused with the signed words → `face.emotion` / `face.affect`). Speech =
the `tts` service: `models/Speech-model-v4-TTS` on the GPU (youthful male / female voice, 7 emotions, a pause where a sign is below the threshold; rollback `SPEECH_MODEL_DIR=./models/Speech-model-v3-TTS`), MMS-TTS Thai
(CPU) as the fallback voice. Another forward model: `THAISLM_MODELS_DIR=./models/archive/Jack-model` (v8.1).
(optional) put `OPENAI_API_KEY=...` in the root `.env` to let an LLM write the Thai sentence (otherwise a rules composer does it).

## What you can do

| mode | how | what happens |
|---|---|---|
| **บันทึกเอง** (record) | เปิดกล้อง → เริ่ม → sign a sentence → หยุด → ประมวลผล | landmarks of the recorded frames go to the API; the result (words, sentence) is shown and spoken |
| **โหมดสด** (live) | เปิดกล้อง → choose โหมดสด → raise your hands and sign; put them down to finish | hands up = an utterance starts, hands down for 1.5 s (setting: 0.9 / 1.5 / 2.5 s — longer if you sign word by word) = it ends and is translated + spoken automatically, again and again. A hand raise shorter than 0.6 s is skipped quietly |
| **แปลวิดีโอ** (`/video`) | pick or drop a video file | the clip plays while MediaPipe reads it **in your browser** (the camera's detector, hand fill and face crops); the request follows the model's live-mode rules and is sent as soon as the hands are down, so the answer is usually ready when the clip ends |
| **ให้เซิร์ฟเวอร์แยกจุด** | `/video`, when the browser cannot decode the file | the server extracts the landmarks (same MediaPipe model in Python; slower) |

Options (remembered in this browser):

| option | default | what it does |
|---|---|---|
| เสียงพูด | ออกเสียงทุกผล | `ไม่ออกเสียง` · `เฉพาะที่มั่นใจ` (only a sentence the evidence supports) · `ทุกผล` (also an uncertain reading — the card marks it "(ไม่แน่ใจ)"). The 🔊 button on any card speaks it on request. Speech is played through Web Audio unlocked by your first click, so live-mode results (which arrive without a click) are heard |
| สะกดนิ้ว | อังกฤษ A–Z | fingerspelled letters: English A–Z (the one-handed manual alphabet Thai deaf schools teach), Thai ก–ฮ + 7 vowels, both, or off. Consecutive letters become one name ("J A C K" → **JACK**); speech reads Latin letters by their Thai names ("เจ เอ ซี เค") |
| คลังคำ | บทสนทนาประจำวัน | the daily-conversation vocabulary, or the full ~10k-concept dictionary (more words, less certainty) |
| LLM | on | writes the Thai sentence when some signs are uncertain; when every sign is confident the rules composer is used (no 1–3 s wait) |
| ปรับภาพอัตโนมัติ | on | brightness / contrast / white balance (and display sharpening) adapted every 0.3 s — dark rooms and washed-out webcams look alike to MediaPipe |
| ทดลอง: ขมวดคิ้ว = ไหม | off | experimental yes/no-question cue measured against your own resting face (not reliable across signers: 0/8 on an unseen signer) |

**ท่าของฉัน (personal sign memory).** Click a word on a result card → choose the right word → that segment is remembered for you
(in this browser only; up to 3 examples per word, averaged into one prototype on the server). On unseen TSL51 test sentences of
a new signer, remembering 2 examples per word raised recall 0.65 → 0.80 and confident-correct words 141 → 178 while confident errors
went 14 → 12. The shared model never changes.

On the camera view: body and hands (boxed, labelled มือซ้าย / มือขวา) and one orange box around the face with the live emotion — the
face itself is not covered; the "ตรวจพบ" bar still checks that face, brows / expression and both hands are extracted. The HUD shows
the MediaPipe mode and fps; a progress bar shows the real server stages while a sentence is processed. In live mode the utterance is
sent after 0.5 s of hands-down, so the result is usually ready when the pause ends.

**Live FPS A/B diagnostic (opt-in):** open `http://localhost:8091/?perf=nofx` to skip the separate CPU blendshape pass and browser
expression-model update during live capture. Pose, hand and face-mesh landmark extraction are unchanged; blendshape scores are
cleared in this mode, so face cues and the live expression display are disabled for the diagnostic utterance. The HUD adds `nofx`,
and, when request caching is enabled, live API requests record `perf_mode` plus timestamp-derived `client_fps` in
`cache/live_requests/`. Compare against the normal URL using the same camera, signer, lighting and signing pace. Without the query
flag, behavior is unchanged. To revert, remove `?perf=nofx` (or reload the normal URL).

**Speed / robustness, chosen automatically per machine:** MediaPipe runs fully on the GPU when the browser's WebGL can run the
face-expression model; on GPUs where that model fails ("No support of const") it runs body / hands / face mesh on the GPU every frame
and the expressions on the CPU every 5th frame (≈ 1.5–3× faster than CPU-only); otherwise CPU only. A frame that fails never stops
the camera loop. Light correction (the same rule as the server's for uploads) raised hand detection on test videos from 0.61 → 0.69
(dark), 0.70 → 0.74 (over-bright), 0.69 → 0.73 (low contrast) and left good footage unchanged.

Every word is shown with its evidence: green = confident, amber `word?` = uncertain, red `[?] ≈ word` = a sign the model does not
know (nearest learned word).


**v7.4 (camera & cards):** the camera opens in its full-sensor mode (native aspect, often 4:3 — the widest and tallest view it has, zoom at minimum) and the stage takes that shape; hands are drawn as their 21 tracked points (the model's input), no boxes; the face box shows the live expression from a trained model (face-api FaceExpressionNet on the MediaPipe face crop, ~7 ms, ≤ 7×/s; blendshape rules only if it cannot load), e.g. “😊 ยิ้ม → มีความสุข”. Result cards have a stable identity, so a word taught on one card stays on that card when new results arrive (before, the ✓ moved to the newest card).

**v7.3 (after real webcam tests):** a word is shown, spoken and used in the sentence only when its calibrated P(correct) ≥ 0.8
(`models/spotting.json` "accept_min"; 0.7 on branch pitty — same precision, ~2× more confirmed words, see pitty/TUNING_REPORT.md); others appear as **[?]** (no guessed word) — click one, pick or type the word you signed,
and it is remembered for you. Live mode ignores movements shorter than 1.2 s / with < 0.6 s of hands up (scratching, adjusting) and
uses the body's wrist points too, so a hand that drops out for a moment no longer ends the sentence; hand drop-outs ≤ 0.5 s are
interpolated (`hand_gap_s`). Saved settings were reset (an earlier "full vocabulary + both alphabets" setting made it slow and
noisy). Each utterance's landmarks + result are kept in `cache/live_requests/` for diagnosis (landmarks only, no video;
`THAISLM_SAVE_REQUESTS=` disables it); `python scripts/replay_live.py <folder>` replays them through the running service.

## Architecture (micro-services)

```
browser ─ camera → MediaPipe Holistic (WASM, @mediapipe/tasks-vision 1.0.1) → landmarks only (no video leaves the device)
   │  POST /api/v1/translate/stream {frames, width, height, vocab, llm, speak, face_question, face_baseline}
   ▼
gateway (nginx :8080) ──/───► web       Next.js 16 (React 19) UI
                     ├─/api/► sign-api  Go front door ─(Unix socket, binary tensors)─► N Python workers: FastAPI app + ONNX Runtime + NumPy
                     └─/tts/► tts       FastAPI + Speech v4 (ThonburianTTS fine-tuned, GPU; MMS-TTS Thai CPU fallback)
sign-api → tts (internal) when speak=true · sign-api → OpenAI (optional) for the sentence layer
```

| service | folder | image | notes |
|---|---|---|---|
| gateway | `webapp/gateway/nginx.conf` | nginx:1.27-alpine | one origin (camera needs a secure context → localhost is fine; use HTTPS in production); resolves scaled replicas through Docker DNS |
| web | `webapp/web` | node:22-alpine (Next.js standalone) | serves MediaPipe WASM + the `.task` model from its own origin |
| sign-api | `webapp/api` (+ `webapp/api/go`) | python:3.11-slim + a static Go binary | mounts `./models` read-only (`THAISLM_MODELS_DIR` to use another model folder). Go front door (`SIGN_FRONT=go`, default): routing, JSON → tensors, a pool of warm Python workers (`worker.py` imports the unchanged `app.py`), supervisor + health + restart, bounded worker memory. `SIGN_FRONT=python` = the old single `uvicorn app:app` (rollback, no rebuild). State: `GET /api/v1/front` |
| tts | `webapp/tts` | pytorch 2.7 CUDA runtime + f5-tts | `SPEECH_MODEL_DIR` (default `models/Speech-model-v4-TTS`) mounted; MMS voice + Vocos baked in; GPU reserved when detected (`docker-compose-override/gpu.yml`); else `Dockerfile.cpu` (python 3.11 + CPU torch 2.7.0, amd64 / arm64) |

API reference: `GET /api/v1/health · /api/v1/info · /api/v1/vocab`, `POST /api/v1/translate`, `POST /api/v1/translate/video`
(multipart `file`), and the same two as `…/stream` (NDJSON: `{"stage","p"}` progress lines, then `{"result"}`; the gateway does
not buffer them), `POST /tts/v1/speak {text, voice: male|female, speed?, gap_s?}` → `audio/wav` ("…" / "[?]" in the text = a pause). Interactive docs: http://localhost:8080/api/docs
is not exposed through the gateway by default; run `docker compose exec sign-api curl localhost:8000/docs`.

## Scaling to a product

* sign-api is stateless and CPU-only → horizontal scaling behind the gateway (or any load balancer / Cloud Run / k8s HPA); a GPU
  node can serve the same image with `onnxruntime-gpu` and `ORT_DEVICE=cuda`.
* Inside one container the Go front door runs `SIGN_WORKERS` Python workers (empty = auto: 1 per 6 CPUs and ≈ 3.5 GB RAM each after 4 GB
  for the rest of the stack — a 7.5 GB laptop gets 1, a 16 GB / 12-thread machine 2). More workers = more people translating at the
  same time (measured, 3 users: throughput +22 %, p50 3.3 → 2.3 s with 2 workers; result_reporting/go_adoption_v1.md); a crashed worker is restarted while the others keep serving.
  Results are bit-identical to the Python-only service (`scripts/latency_opt/go_front_check.py`, `go_front_tensors.py`).
* Pose extraction runs on the user's device, so server cost per request is small (one encoder pass per utterance + a few windows).
* Models are a mounted volume: a new bank (new words / signers) is a file swap, no rebuild.

## Development without Docker

```bash
cd webapp/web && npm install && npm run dev                    # http://localhost:3000 (proxies /api → :8000, /tts → :8001)
uvicorn app:app --app-dir webapp/api --port 8000               # from the repo root, env THAISLM_MODELS=models
uvicorn app:app --app-dir webapp/tts --port 8001
```
