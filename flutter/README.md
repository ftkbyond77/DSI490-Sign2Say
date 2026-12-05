# ThaiSLM Mobile (Flutter · Android / iOS / web)

**Hybrid edge–cloud (v2).** On Android the phone runs MediaPipe itself (camera → landmarks) and sends the server only the landmarks — the
same request the web's camera path sends. Every model that decides a word, the face expression, the sentence and the voice stays on the
server, unchanged. Report: `result_reporting/flutter/flutter_dev2.md`.

Three ways to translate, the same as the web:

| Mode | What happens | Server endpoint |
|---|---|---|
| **สด (live)** | raise a hand → a sentence starts; hands down → it ends; words appear while signing; the result is spoken | WS `/api/v1/live` (live words) + `POST /api/v1/translate/stream` (the result) |
| **เริ่ม–หยุด (start–stop)** | press, sign, press — the landmarks are already extracted, only the request is left | `POST /api/v1/translate/stream` |
| **คลังวิดีโอ (upload)** | a gallery video, read on the phone (the server's own sampling + hand recovery); a slow phone hands the video to the server instead | `POST /api/v1/translate/stream` (or `/translate/video/stream`) |

Other services: voice `POST /tts/v1/speak` · face overlay `POST /api/v1/face` · text → sign `POST /t2s/translate` · avatar `/text?q=…` (web view).
The web build (`/m/`) runs the same three modes in any phone browser (iPhone Safari included) with MediaPipe **in the browser** — the
website's own worker (`webapp/web/public/workers/holistic.worker.js`), same models and packing — through the same Dart engine
(`lib/core/platform/edge_web.dart`). A native iOS app is not ported yet (needs a Mac).

## Testing on a phone over the LAN (Wi-Fi)

Browsers give the camera only to `https://` pages (or `localhost`), so the gateway gets an opt-in HTTPS port with a private certificate:

```powershell
python scripts/lan_https.py                                                    # once (again when the PC's IP changes)
docker compose -f docker-compose.yml -f docker-compose-override/lan-https.yml up -d gateway
```
* Phone, once: open `http://<PC IP>:8080/lan-ca.crt` and trust it — iPhone: Settings → General → VPN & Device Management → install;
  then Settings → General → About → Certificate Trust Settings → turn on "ThaiSLM LAN test CA". Android: Settings → Security →
  Encryption & credentials → Install a certificate → CA certificate.
* Then open `https://<PC IP>:8443/m/` (Windows firewall: allow TCP 8080 and 8443).
* Android app over the LAN: install the APK, then Settings → server address `http://<PC IP>:8080`.

The camera screen shows what MediaPipe sees (ตัว / มือซ้าย / มือขวา / หน้า), the frame size and fps, and a hint when no body is in view
(Holistic needs the shoulders before it looks for the hands). On the Android **emulator** the laptop webcam becomes a portrait phone camera:
only a tall slice of the webcam picture reaches the app, so sit back until head-to-waist is inside it.

## Run

```powershell
docker compose up -d                       # the server (repository root)
cd flutter
flutter run -d emulator-5554               # Android emulator → http://10.0.2.2:8080 automatically
flutter build apk --release                # phone APK (arm64 + x86_64); install with adb install -r
flutter build web --base-href /m/          # web build, served by the gateway at http://localhost:8080/m/
flutter run --dart-define-from-file=.env   # a deployed server (see .env.example)
```

Android emulator with the PC webcam as the phone's front camera: `emulator -avd <name> -camera-front webcam0`.
A video instead of the camera (demo / test): `flutter run --dart-define=THAISLM_REPLAY=/sdcard/Android/data/com.thaislm.thaislm_mobile/files/clip.mp4`.

## How the phone side works (`android/app/src/main/kotlin/com/thaislm/thaislm_mobile/edge/`)

* The overlay (face corner box + expression, orange hands) is drawn by Flutter (`lib/ui/landmark_overlay.dart`, the website's look), the
  same on Android and the web build.
* `Extractor.kt` — a port of the web's MediaPipe worker: the web's own `holistic_landmarker.task` / `hand_landmarker.task` (bundled from
  `webapp/web/public/models`, one copy in the repository), VIDEO mode, the same options, the same packing (MESH68, 52 blendshapes, 4-decimal
  rounding) and the same full-frame hand fill. Delegate: GPU → GPU+CPU (blendshapes on the CPU every 8th face frame) → CPU, each tested on a frame.
* `HandRecovery.kt` — the server's hand recovery layer, used only when reading a video file (so upload = the server's video path).
* `FaceCropper.kt` — the face branch's 48 / 96 px gray crops (the web's / server's box rule), late fusion only.
* `EdgePlugin.kt` — CameraX (RGBA, upright, latest frame only) → MediaPipe → one binary event per frame to Dart; the preview is a Flutter
  texture of the analysed frame with its landmarks drawn on it; video files decoded on a second thread.

Dart: `lib/core/engine.dart` (the web's `useSignEngine`: live state machine, early request, start–stop, upload), `lib/core/rules.dart`
(hands-up / end-of-sentence rules, unit-tested), `lib/core/api.dart` (gzip landmark request, live socket, face overlay).

## Benchmark (developer)

`scripts/latency_opt/mobile_bench.py` — old (video upload) vs new (on-device landmarks) on the same labelled clips; `device` runs the in-app
benchmark page (`lib/ui/bench_page.dart`, opened only when `bench/run.json` is in the app's private folder) over clips pushed to
`/sdcard/Android/data/com.thaislm.thaislm_mobile/files/bench/in`.

## Build notes (this Windows machine)

* `android/gradle.properties`: `-Duser.language=en` (a th-TH locale makes Java use Buddhist years, which break the APK zip dates) and
  `kotlin.incremental=false` (project on D:, pub cache on C:). Run Gradle / `flutter build apk` from a normal terminal (the agent sandbox
  blocks the JVM's loopback sockets).
* NDK 28.2 is required (a camera dependency compiles C). minSdk 28 (Android 9: the upload decoder).
* MediaPipe Tasks 1.0.0 needs `protobuf-java` instead of its POM's `protobuf-javalite`, and release builds without R8 shrinking (both in
  `android/app/build.gradle.kts`, with the reason).
* iOS needs a Mac (Xcode) to build; `ios/Runner/Info.plist` already has the camera / photo-library texts and allows http for development.
