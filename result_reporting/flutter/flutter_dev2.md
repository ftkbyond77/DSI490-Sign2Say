# ThaiSLM Mobile v2 — Hybrid edge–cloud (2026-12-01)

Prompt: `prompt/phase4-mobile/m-prompt1.md`. Goal: cut the mobile waiting time (old Start–Stop ≈ 18.5 s, 83 % server MediaPipe) without
changing Sign / Face / TTS quality, and give the app all three sign→text services of the web (Live, Start–Stop, Upload).

**Result in one line.** On Android the phone now runs MediaPipe itself and sends only landmarks; the server's work per request drops from
**9.8 s to 0.6 s (p50)** and the request from **2.8 MB to 0.38 MB**; after Stop / hands-down only the request is left. The models, thresholds,
calibration, language layer and TTS are untouched. Recognition is **not bit-identical** to the server's video reader (different decoder /
hardware), but after three measured fixes it is at the same level: pooled token WER **0.383 vs 0.367** on 19 labelled clips (23 vs 22 errors in 60 reference tokens), the same face expression on 18/19.


| Mobile, same 19 clips | v1 (latest: video upload) | **v2 (this work)** |
|---|---:|---:|
| Start–Stop: Stop → text, p50 / p90 | 9.9 / 26.1 s (+ the video upload on a real network) | **1.1 / 2.4 s** |
| Start–Stop: Stop → voice, p50 | text time + TTS | **2.1 s** |
| Live mode | not available | **new**: text and voice at the end of the sentence (+0.00 s / +0.01 s p50) |
| Upload mode, server side, p50 | 9.8 s | **0.6 s** (phone reads the file; slow phones auto-route to the server) |
| Server MediaPipe per request | 5.7–30.5 s (82 % of the time) | **0** |
| Request size, p50 | 2.82 MB (video) | **0.38 MB** upload / **0.30 MB** start–stop |
| Sign words (upload, pooled token WER) | 0.367 | 0.383 (22 → 23 errors / 60 tokens) |
| Face expression (face_fer), same as server | — | 18 / 19 clips |
| TTS model / voice / NFE | unchanged | unchanged |
| Cost | — | $0 (local machine only; benchmarks with LLM off) |

Measured on this PC (Docker stack) + the Android 17 x86_64 emulator; no physical phone was available (see 4.3).

---

## 1. Architecture

### Before (v1, cloud-only)
```text
Phone: record 720p MP4 ──(2–12 MB upload)──► server: decode + MediaPipe Holistic (5.7–30.5 s, 82 % of the time) ► sign ► face ► language ► TTS
```
The web, in contrast, already ran MediaPipe in the browser (`webapp/web/public/workers/holistic.worker.js`) and sent landmarks
(`POST /v1/translate`, `WS /v1/live`). Only the phone used the slow server-side video path, and it had Start–Stop + Upload, no Live mode.

### After (v2, hybrid edge–cloud)
```text
 PHONE (Android, Kotlin edge/ + Flutter)                                   CLOUD (unchanged models)
 CameraX ImageAnalysis (RGBA, upright, keep-latest) ─┐
 or a gallery video (decoder thread, server sampling)├► MediaPipe Holistic + hand fill (same .task files as the web)
                                                     │   (+ hand recovery, INTER_AREA, BT.601 for files = the server's reader)
                                                     ├► face crops 48/96 px (face branch, late fusion)
                                                     └► Dart engine (= web useSignEngine) ── gzip JSON ─► /v1/translate/stream ► sign ► face ► language
                                                          live: WS /v1/live (partial / confirmed words)                         └► /tts/v1/speak
```
**Why this split.** It is the point where the data shrinks most (a frame → 446 numbers) and no model decision moves (Neurosurgeon-style
partitioning, related-work Y1). Moving the sign / face networks to the phone (ONNX Runtime Mobile) was not done: the prompt requires evidence first,
and the remaining server time is already 0.3–2.5 s.

### Responsibilities
| Layer | Does | Files |
|---|---|---|
| Kotlin `edge/` | camera, decoding, MediaPipe, face crops, preview texture; one binary event per frame | `Extractor.kt`, `HandRecovery.kt`, `AreaResize.kt`, `FaceCropper.kt`, `EdgePlugin.kt` |
| Dart engine | the web's live state machine, early request, start–stop, upload, speech, face overlay | `lib/core/engine.dart`, `rules.dart`, `edge.dart`, `api.dart` |
| UI | camera screen with **สด / เริ่ม–หยุด / คลังวิดีโอ**, live words, hints, result strip | `lib/ui/sign_camera_page.dart`, `translate_page.dart`, `settings_page.dart` |
| Server | gzip request bodies (lossless) — the only backend change | `webapp/api/go/main.go` (`readBody`, test), `webapp/api/app.py` (`_translate_body`) |

**Native ↔ Dart.** Landmarks stay in one compact binary vector per frame (`Float64List[454]`, doubles so the 4-decimal values stay exact); the
Dart engine needs them anyway (hands-up rules, live socket, the final request), so they are sent once, not re-serialised per consumer. Frames
are never sent as images to Dart: the preview is a Flutter texture the native side draws (the analysed frame + its landmarks, always aligned).

## 2. Three modes on the phone (= the web)
| Mode | Phone | After the user finishes |
|---|---|---|
| **Live (new on mobile)** | a real raised hand for 250 ms starts a sentence (model pre-roll 1.5 s); frames stream to `WS /v1/live` → partial (faded) / confirmed (solid) words; hands down for the end wait (0.9/1.5/2.5 s) ends it; the same request is sent early (0.8 s after hands-down) and used if nothing changed; only the final result is spoken | request already running |
| **Start–Stop** | frames extracted while recording (no video file) | the request only |
| **Upload** | the phone reads the file with the server's own rules (≤ 25 fps on frame times, ≤ 1280 px by area averaging, BT.601 colours, hand recovery, face crop every 0.2 s); measured-speed routing sends the video to the server instead when this phone is slower than ~80 ms/frame | — |

All rules are ports, not new logic (Dart `Rules` unit-tested against the web's cases; Kotlin extractor = the worker's packing, options and hand-fill
rules). Not shown or spoken before the sentence is over: provisional words are display-only.

## 3. Quality — accuracy is not traded for speed

### 3.1 How it was checked
19 labelled clips (5 `data_test` sentences + the owner's 14 iPhone clips, references in `modules/lexicon.py`). The **old path** = the clip
uploaded to `/v1/translate/video/stream` (server MediaPipe 1.0.1). The **new path** = the same clip read by the app on the device (x86_64 emulator,
Android 17, MediaPipe Tasks 1.0.0, CPU) → landmarks → the same server. `llm=0` (no OpenAI calls; words do not depend on it), `speak=0`.
Tools: `scripts/latency_opt/mobile_bench.py old | ref | device | new | parity | compare | fps | summary`.

### 3.2 What differed, and the fixes (each measured)
| Finding | Evidence | Fix |
|---|---|---|
| Android's sync API throws "Packet is empty" when nobody is in view | the web's API returns an empty result there | mapped to the same empty frame — `test1`: 478/786 empty frames on **both** |
| The server's video reader runs **hand recovery** (the web does not) | server with recovery off: words change on 4/19 clips | `HandRecovery.kt` (rule-for-rule port) used for **uploads only**; camera modes keep the web's rules |
| Resize filter: server `INTER_AREA`, phone bilinear | host test, same graph: pose moves **11.2 px** (1280×720) | `AreaResize.kt` (exact fractional-coverage area mean) |
| Colour matrix: OpenCV decodes with BT.601, Android HD decoding uses BT.709 | host test: 601 vs 709 frames → pose **16.5 px**, right hand 2.0 px; SD `.mp4`s already matched | BT.709 → BT.601 RGB matrix for HD files |

### 3.3 Result
Upload mode (the phone reads the file; final build), 19 clips, server unchanged:

| | server video path (old) | phone, web-camera rules | phone + hand recovery | + INTER_AREA | + BT.601 colours (**final**) |
|---|---:|---:|---:|---:|---:|
| pooled token WER | **0.367** | 0.417 | 0.400 | 0.383 | **0.383** |
| clips with identical words | 19 | 12 | 13 | 15 | 14 |
| clips with the same face_fer expression | 19 | 18 | 18 | 18 | 18 |

The 5 clips that still differ (final): 1 better, 2 worse, 2 same WER — all five are clips the server itself already reads wrongly (server WER 0.17–1.5).
For scale, the server's own extractor variant without hand recovery changes words on 3/19 clips (WER 0.367), and 25 → 15 fps changes 3–4.
`J` (fingerspelled) on IMG_3302 was lost before the resize fix and is back after it.

Landmark agreement, phone vs server, frames matched by time (median over clips, final build):

| clips | frames with a hand (agreement L / R) | pose, visible upper body | left hand | right hand | face (68 pts) |
|---|---:|---:|---:|---:|---:|
| 5 `.mp4` (SD, no resize) | 0.99 / 0.99 | 2.2 px | 1.3 px | 1.6 px | 0.16 px |
| 14 iPhone 1080p HEVC | 0.99 / 1.00 | 15.7 px | 8.4 px | 3.3 px | 0.27 px |

Who-is-in-view is identical (`test1`: 478/786 empty frames on both). The 1080p pose points stay sensitive to decoder details (chroma
up-sampling, rounding) even after the resize and colour fixes; the hands — what the sign model reads most — are within a few px.

### 3.4 Frame rate (prompt §5)
The server's landmarks of the 19 clips thinned to lower rates (the server's own sampling rule) and read by the unchanged server:
| target rate (server sampling rule) | effective median fps | pooled WER | clips with the same words as full rate |
|---|---:|---:|---:|
| 30 (all frames) | 30.2 | 0.367 | 19/19 |
| 25 | 30.2 | 0.367 | 19/19 |
| 20 | 15.2 | 0.317 | 16/19 |
| 15 | 15.1 | 0.333 | 15/19 |
| 12.5 | 10.2 | 0.400 | 13/19 |
| 10 | 10.1 | 0.400 | 13/19 |

(30 fps sources can only be thinned to 30 / 15 / 10.) ~15 fps does not raise the pooled WER here but changes words on 3–4 clips; ~10 fps does
raise it. Random 25 % frame loss (≈ 22 fps, the emulator camera rate) on the server's own landmarks: WER 0.367 / 0.383 / 0.367 (3 seeds).
→ The app processes every frame it can (the web's behaviour; no cap) and shows a warning below 15 fps.

### 3.5 Face and TTS
* Face: the face branch reads the phone's crops (same box rule, area-resampled gray 48/96 px); expression agreement with the server path is 18/19 clips (face points within 0.16–0.27 px of the server's).
* TTS: unchanged service, model, voice, NFE, sampling rate; the phone asks for exactly the text the web would say (`speak_text`), prefetching it when
  the live early request returns (same audio, earlier).


### 3.6 Found by running it (and fixed)
| Problem | How it showed | Fix |
|---|---|---|
| Face crops of an earlier camera session leaked into the next request (each session's frame clock restarts) | requests of 5 MB instead of 0.3 MB in the replay test | the crop / frame buffers are cleared when a session opens |
| MediaPipe Tasks 1.0.0 Java code needs the full protobuf runtime (its POM pulls `protobuf-javalite`) | `No virtual method build()…Any$Builder` at the first frame | `protobuf-java` 4.26.1 instead |
| R8 (release shrinking) breaks MediaPipe (reflection on proto fields, Flogger's caller lookup) | `Field platform_ … not found`, `no caller found on the stack` | release built without code shrinking (the APK is mostly native libs + models) |
| First camera open slow where the GPU graph fails (two GPU set-ups tested first) | ~25 s on the emulator | MediaPipe preloads when the app starts; a failed GPU is remembered for 30 days ("auto" then asks for the CPU at once) |
| Upload reading 199 ms/frame after the server-reading fixes | per-frame 17 MB of temporary buffers for 1080p | one-pass area resize + colour with reused buffers: 146 ms/frame (emulator) |

## 4. Speed

### 4.1 Upload / server side (same 19 clips, gateway on this PC)
| metric | old: upload the video | new: on-device landmarks |
|---|---:|---:|
| server MediaPipe, p50 | 7.83 s (82 % of the old wall time) | **0 s** |
| server total, p50 / p90 | 9.84 s / — | **0.59 s** / 2.8 s |
| request size, p50 (max) | 2.82 MB (12.6 MB) | **0.38 MB** (0.87 MB; gzip, 802 kB JSON) |
| wall time server side (request in → result), p50 / p90 / p95 | 9.92 / 26.1 / 26.1 s | **0.63 / 1.47 / 1.50 s** |

Measured over the PC's loopback, so the old path's upload of 2–12 MB is still free here; on a 10 Mbit/s mobile uplink it would add ≈ 2.3 s
(p50) to 10 s (12.6 MB), the new request ≈ 0.3 s (computed, not measured). The landmark JSON is 2.1× smaller with gzip; the base64 face crops
are most of the remaining bytes.

Upload on the emulator itself: reading the file costs 146 ms/frame (p50, decoder thread + MediaPipe + hand recovery), i.e. 20.7 s p50 per clip —
**slower than the server's own reading** on this emulated CPU. That is exactly the case the measured-speed routing handles: above ~80 ms/frame the
app hands gallery videos to the server (the old path), so a slow device is never slower than before, while a phone that reads faster frees the
server.

### 4.2 Camera modes on the emulator (clip replayed through the camera path in real time)
Each of the 19 clips played through the camera code path in real time (two rounds, all 19 clips each); the result requests carry the frames
the phone extracted while the clip played.

| mode | metric | round 1 p50 / p90 / p95 | round 2 p50 / p90 / p95 |
|---|---|---:|---:|
| **Start–Stop** | Stop → text on screen | **1.15** / 2.35 / 3.14 s | **1.06** / 2.36 / 3.14 s |
| | Stop → voice starts | **2.08** / 4.22 / 4.22 s | **2.19** / 4.09 / 4.09 s |
| | request size p50 | 309 kB | 299 kB |
| **Live** | end of sentence → text (the early request had already answered) | **0.00** / 0.38 / 1.11 s | **0.00** / 0.70 / 0.86 s |
| | end of sentence → voice starts (prefetched) | **0.01** / 1.22 / 1.22 s | **0.01** / 1.35 / 1.81 s |
| | early request round trip | 0.64 / 2.13 / 2.31 s | 0.58 / 2.18 / 2.28 s |
| | utterances / early request used | 25 / 25 | 25 / 25 |

**Live in user terms:** the sentence ends by the web's rule — hands down for the end wait (1.5 s default; 0.9 s selectable) — and the text and
voice are there at that moment. Compared with the web's live mode in Chrome (2.31 s text / 3.66 s voice after hands down, `go_adoption_v1.md`)
and the old mobile (no live mode; Start–Stop 9.9 s p50 on this PC, 18.5 s in `go_benchmark.pdf`).
In wall-clock terms the replay's "hands down → end" was 4.6 s because decoding 1080p HEVC on the emulator runs slower than real time (the rule
counts camera time); a real camera does not have this.

**Camera-mode quality at a realistic frame rate** (replay slowed 4× so the emulator analyses ~75 % of the frames ≈ 22 fps; frames keep their
camera times): 

| | pooled WER | clips with the server's words |
|---|---:|---:|
| server video path, whole clip (reference) | 0.367 | 19/19 |
| server landmarks, 25 % random frames dropped (3 seeds) | 0.367–0.383 | — |
| server landmarks + 3 s empty tail + 25 % dropped | 0.400 | — |
| phone **Live**, emulator camera path (decoder colours / server colours) | 0.417 / **0.415** | 10 / 11 |
| phone **Start–Stop**, emulator camera path (decoder colours / server colours) | 0.483 / **0.450** | 10 / 10 |

Live is +0.048 over the whole clip — the same cost the earlier web analysis measured for cutting sentences live (EA-for-v12: +0.048), i.e. the
phone's live mode behaves like the web's. For Start–Stop the replay harness itself adds part of the gap: Stop was pressed only after the clip's
3-s empty tail, and ~25 % of frames were dropped (server landmarks with both: 0.400). The rest (≈ +0.05) is not attributed: these 19 clips were
not run through the web's camera path in Chrome, so there is no same-clip web baseline; this is the first item of the remaining work.
The camera modes deliberately reproduce the **web's camera path** (no hand recovery, hand fill with pauses), not the server's video reader.

### 4.3 What the emulator can and cannot say
The emulator's MediaPipe runs on an emulated x86 CPU only (both GPU set-ups fail their test frame): MediaPipe ≈ 46–52 ms per 720p camera frame (Holistic + hand fill), 146 ms per file frame with hand recovery and 1080p decoding. A mid-range ARM phone runs the
same graph several times faster (GPU first, as on the web), so the **on-device extraction times here are pessimistic**, and in the camera modes
they are spent while the person signs. The **server-side and request numbers are not emulator-dependent.** No physical phone was attached, so
battery / temperature / phone RAM were not measured (listed as remaining work).

## 5. Build and run
```powershell
docker compose up -d
cd flutter
flutter build apk --release --split-per-abi        # arm64 / armeabi-v7a / x86_64 APKs
flutter run -d emulator-5554                       # emulator → http://10.0.2.2:8080
```
* Server change: rebuild sign-api once (`docker compose build sign-api`); older clients still work (no gzip header = as before).
* Android notes: MediaPipe 1.0.0 needs `protobuf-java` (its POM's `protobuf-javalite` fails at run time), release builds without R8 (MediaPipe
  reflection), minSdk 28, models bundled from `webapp/web/public/models` (one copy).
* iOS: not ported (needs a Mac); iOS and the `/m/` web build keep the cloud path.

## 6. Remaining work and risks
* **Same-clip camera baseline**: play the 19 clips through the web's camera path in Chrome (fake camera) and through the phone, so the camera
  modes are compared with their own reference (only the upload mode has a same-path reference today).
* **Real-phone measurement**: per-frame MediaPipe time (CPU vs GPU), camera fps, battery, temperature, RAM on a low-end and a high-end Android.
* iOS native extractor (Swift MediaPipe Tasks) — the Dart engine is ready for it.
* On-device sign inference (ONNX Runtime Mobile) — only if real-phone numbers show the server request is the remaining bottleneck.
* Residual upload differences come from different decoders / MediaPipe builds (1.0.0 Android vs 1.0.1 server) and borderline clips; the camera
  modes are by design equal to the web's camera path, not to the server's video reader.
