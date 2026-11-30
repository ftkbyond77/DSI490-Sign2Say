# ThaiSLM Mobile (Flutter · iOS / Android / web)

Cloud-based client of the ThaiSLM server: the phone records one signed sentence and shows the result; every model runs on the
server behind the gateway (`docker-compose.yml`). Endpoints used — the same as the web:

| Feature | Endpoint |
|---|---|
| sign → text (+ progress) | `POST /api/v1/translate/video/stream` (server-side MediaPipe on the uploaded clip) |
| voice | `POST /tts/v1/speak`, `POST /tts/v1/warm` |
| text → sign (gloss order) | `POST /t2s/translate`, `GET /t2s/examples` |
| 3D avatar | the web page `/text?q=…` in an in-app web view |
| status | `/api/v1/health`, `/tts/v1/health`, `/t2s/health` |

Display rules (`[?]`, word filter 0 / 50 / 80 %, spoken text) are ported 1:1 from `webapp/web/lib/shown.ts` (see `test/models_test.dart`).

## Run

```powershell
docker compose up -d                       # the server (repository root)
cd flutter
flutter run -d emulator-5554               # Android emulator → http://10.0.2.2:8080 automatically
flutter build web --base-href /m/          # web build, served by the gateway at http://localhost:8080/m/
flutter run --dart-define-from-file=.env   # a deployed server (see .env.example)
```

Android emulator with the PC webcam as the phone's front camera:
`emulator -avd <name> -camera-front webcam0`.

## Camera auto-detect

Cameras are listed at run time (front first, flip when there are more). Modes are tried best → safest: 720p at a fixed 30 fps
(constant frame rate), 720p at the camera's own rate, 480p. If recording at the fixed rate fails, the camera reopens at its own rate.
The app and the capture orientation are portrait-locked; phones store portrait clips with rotation metadata, which the server applies
(`CAP_PROP_ORIENTATION_AUTO` in `modules/mediapipe_pose.py` / `modules/face_fer.py`).

## Build notes (this Windows machine)

* `android/gradle.properties`: `-Duser.language=en` (a th-TH locale makes Java use Buddhist years, which break the APK zip dates) and
  `kotlin.incremental=false` (project on D:, pub cache on C:).
* NDK 28.2 is required (a camera dependency compiles C).
* iOS needs a Mac (Xcode) to build; `ios/Runner/Info.plist` already has the camera / photo-library texts and allows http for development.
