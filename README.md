# ThaiSLM — Thai Sign Language ↔ Thai text & speech

ThaiSLM translates in both directions in one web app:

* **Sign → text → speech:** the browser camera tracks the body, hands and face (MediaPipe). The server spots each sign, writes a Thai
  sentence and speaks it in a male or female voice, with the emotion read from the signer's face.
* **Text / speech → sign:** you type or say Thai or English text and a 3D avatar signs it, using a library of recorded signs.

Everything runs in Docker and opens as one site: **http://localhost:8080**.

| service | what it does |
|---|---|
| `gateway` | nginx: the only public port (8080). It routes to the services below and shows a "starting" message until each one is ready |
| `web` | Next.js front end for both directions (camera + MediaPipe in the browser, the 3D avatar) |
| `sign-api` | sign recognition (Go front door, Python + ONNX Runtime workers). It sizes its own worker count to the machine's memory and CPUs |
| `tts` | Thai speech. On an NVIDIA GPU: the v4 voice (7 emotions). Without one: the MMS Thai voice on the CPU |
| `reverse-api` · `reverse-speech` | text → sign motion; speech recognition (Whisper) and English → Thai translation |
| `autodetect` | a one-shot check on every start: CPU type, CPUs, memory, disk, missing model files, GPU or CPU voice |

Developer, research and training notes: [README-dev.md](README-dev.md) · details on the web services: [webapp/README.md](webapp/README.md)

---

## Before you start (all systems)

| need | minimum | recommended |
|---|---|---|
| Docker | Docker Desktop (Windows / macOS) or Docker Engine + Compose v2 (Linux) | latest |
| Memory given to Docker | 6 GB | 10 GB or more (more memory → more users at once) |
| Free disk | 10 GB (CPU) / 25 GB (NVIDIA GPU) | |
| Git + Git LFS | the model files are stored in Git LFS | |
| GPU | not needed | an NVIDIA GPU makes the voice faster and more expressive |

Get the code and the models (once):

```bash
git clone https://github.com/ftkbyond77/DSI490-Sign2Say.git
cd DSI490-Sign2Say
git lfs install
git lfs pull
```

### The rule, on every system: the first time, run the start script

| | Windows | macOS / Linux |
|---|---|---|
| **first time on this machine** (after clone) | `./start.sh` (in Git Bash) | `./start.sh` |
| **every time after that** | `docker compose up --build` (or the start script again; both are fine) | same |

The start script checks what Docker can use on this machine: an NVIDIA GPU or not, the CPU type (Intel / AMD or ARM / Apple Silicon),
CPUs, memory and disk. It saves the result in `docker-compose.override.yml` (per machine, not committed), then builds and starts.
Docker Compose reads that file by itself, so from then on a plain `docker compose up --build` uses the saved setup. Running the start
script again is harmless: it checks again and rewrites the file (do it after changing the GPU or Docker's memory).

Docker Compose cannot run this check by itself: it has no "use a GPU if there is one" setting, and asking for a GPU that is missing stops
the whole stack. If you skip the start script, the stack still runs, with the CPU voice, and prints `FIRST RUN ON THIS MACHINE?`.

---

## Windows

1. Install **Docker Desktop** and keep its default WSL 2 engine. Start it.
2. *(Optional, NVIDIA GPU)* Install the current NVIDIA Windows driver. Docker Desktop passes the GPU through WSL 2, so nothing else is needed.
3. *(Optional)* Give Docker more memory: Docker Desktop → Settings → Resources (with WSL 2 this is the `memory=` line in `%UserProfile%\.wslconfig`).
4. In the repository folder:

```powershell
./start.sh
```

Run it in **Git Bash**, which comes with Git for Windows (the same install that gives you `git` and `git lfs`): right-click the
repository folder → *Open Git Bash here*, or double-click `start.sh`. WSL also works: run `./start.sh` inside your WSL distro with Docker
Desktop's WSL integration turned on. In PowerShell or cmd, type `& "C:\Program Files\Gitinash.exe" start.sh`. A plain `bash` there may
open WSL instead.

Open **http://localhost:8080**.

---

## macOS (Apple Silicon M1–M4 and Intel)

1. Install **Docker Desktop for Mac** (pick the Apple Silicon or the Intel build). Start it.
2. Docker Desktop → Settings → Resources → set **Memory to 8 GB or more** (the default is often too low).
3. In the repository folder:

```bash
./start.sh
```

Open **http://localhost:8080**.

* The images are built natively for ARM on Apple Silicon (no emulation).
* Docker on a Mac cannot use the Apple GPU (Metal), so the voice is the MMS Thai voice on the CPU. Everything else works the same as on
  other systems. Sign recognition, the face model and text → sign run on the CPU on every system, and the camera tracking runs in your
  browser, which does use the Mac GPU. To try the v4 voice (emotions), run it outside Docker on the Mac CPU: `TTS-Lab/run_tts_native.sh`,
  then `./start.sh --native-tts`. It is slow: about 20 s per new sentence.

---

## Linux (Ubuntu, Debian, Fedora, …; x86-64 or ARM64)

1. Install **Docker Engine** and the **Compose v2 plugin** (`docker compose version` should work). Let your user run Docker without `sudo`:
   `sudo usermod -aG docker $USER`, then log out and back in.
2. *(Optional, NVIDIA GPU)* Install the NVIDIA driver and the **NVIDIA Container Toolkit**:
   `sudo apt install nvidia-container-toolkit && sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`
3. In the repository folder:

```bash
./start.sh
```

Open **http://localhost:8080** (from another computer: `http://<server IP>:8080`).

---

## What you will see on the first start (all systems)

1. `[thaislm] …` lines: what was detected. For example `NVIDIA GPU -> tts on the GPU (CUDA image), amd64, 12 CPUs, 7.4 GiB`, or on a
   Mac `no NVIDIA GPU for Docker -> tts CPU voice image, arm64, …`. Any `WARNING:` line says what to fix (memory, disk, Git LFS).
2. The images are built. The first time this takes about **10–30 minutes**, depending on the machine and the network. Later starts reuse
   the built images and take seconds to a minute.
3. The services start. `autodetect` prints its check and exits (`exited with code 0` is normal). The others keep running.
4. Open **http://localhost:8080** as soon as `web` is up. A feature whose service is still loading shows "starting" and switches on
   by itself. On a GPU the voice is ready after about 1–2 minutes.

Check that everything is up (in a second terminal, in the repository folder):

```bash
docker compose ps          # every service "running" / "healthy"; autodetect "exited (0)"
```

| URL | service |
|---|---|
| http://localhost:8080 | the web app (everything goes through this one port) |
| http://localhost:8080/api/v1/health | sign recognition: `{"ok": true, …}` |
| http://localhost:8080/tts/health/ready | voice: `{"ok": true, …}` once loaded (`503 starting` before that) |

---

## Using the app

Open **http://localhost:8080** in Chrome, Edge or Safari, and allow the camera (and the microphone for speech input).

| page | what you do there |
|---|---|
| `/` home | choose a direction, or the two-person room, and read the short how-to |
| `/sign` sign → text | sign in front of the camera. Choose **live** mode (continuous) or **record** (start / stop). You get the words, the Thai sentence, the voice and the face emotion. Tap a `[?]` word to teach it. **Settings** has the threshold, the voice (male / female) and the other options |
| `/sign/live` | the same in full screen with a large caption, the history and a reply box (the avatar answers in a small window) |
| `/video` | translate a video file instead of the camera |
| `/text` text → sign | type or speak Thai / English. The 3D avatar signs it, with a timeline, speed control and a choice of characters |
| `/chat` | conversation between two people: the signer uses the camera, and the other person types or speaks and the avatar signs it back |
| `/vocab`, `/my-signs` | the vocabulary the system can read (tap a word to see it signed), and your own saved signs |
| `/m/` | the mobile web app (only after `cd flutter && flutter build web --base-href /m/`) |

For best results, keep your upper body and both hands in the frame, with even light and a plain background.

Phones and tablets on the same Wi-Fi can open `http://<PC IP>:8080`. Phone browsers give the camera only to HTTPS pages, so for the
camera use `--lan` (see below).

---

## Everyday use (all systems)

| task | command (Windows: in Git Bash) |
|---|---|
| start, run in the background | `./start.sh -d` |
| start after the first run | `docker compose up --build` (or `./start.sh` again: it re-checks the machine, harmless) |
| stop | `docker compose down` |
| follow the logs | `docker compose logs -f` (one service: `docker compose logs -f tts`) |
| update | `git pull && git lfs pull`, then `./start.sh -d` |
| restart one service | `docker compose restart tts` |
| remove everything (images, cache volumes) | `docker compose down --rmi local -v` (the next start rebuilds from scratch) |
| check the machine only (no start) | `./start.sh --detect` |
| force the CPU voice / force the GPU | `THAISLM_GPU=0 ./start.sh` / `THAISLM_GPU=1 ./start.sh` |
| phones on the local network (camera needs HTTPS) | `python scripts/lan_https.py` once, then `./start.sh --lan` → `https://<PC IP>:8443` |
| more people at once | `SIGN_WORKERS=3 ./start.sh -d` (normally chosen from memory), or `docker compose up -d --scale sign-api=2` |

**Settings** go in a `.env` file in the repository root. Values you set there, or in the shell, always take priority over the detected ones.

* `OPENAI_API_KEY=…` turns on the LLM sentence layer. Without it, sentences are built by rules.
* `THAISLM_MODELS_DIR=./models/model-v10` rolls back the sign model.
* `SPEECH_MODEL_DIR=./models/Speech-model-v3-TTS` rolls back the voice.

The first start takes a while: the images are built, and the voice loads in about 1–2 minutes on a GPU. The site opens as soon as `web`
is up, and each feature switches on by itself when its service is ready.

---

## Troubleshooting

| message / symptom | fix |
|---|---|
| `could not select device driver "nvidia" with capabilities: [[gpu]]` | The saved setup asks for a GPU this machine cannot give. Run `./start.sh` to re-detect, or delete `docker-compose.override.yml` |
| `[thaislm] WARNING: Docker has … GiB of memory` / a service restarts with exit code 137 | Docker is out of memory. Raise the memory in Docker Desktop → Settings → Resources (Linux: close other programs or add swap) |
| `[thaislm] WARNING: … Git LFS pointers` / models fail to load | `git lfs install && git lfs pull`, then start again |
| `[thaislm] WARNING: only … GiB free for Docker` | `docker system prune` (deletes unused images), or give Docker Desktop a bigger disk |
| port 8080 is already in use | stop the other program, or change `"8080:80"` under `gateway` in `docker-compose.yml` |
| `./start.sh: Permission denied` | `chmod +x start.sh`, or run `sh start.sh` |
| Windows: `docker: … working directory 'W:/' is invalid` | an old copy of `start.sh`: `git pull`. It must run in Git Bash or WSL, not in an MSYS shell set up by hand |
| the camera does not open on a phone | phones give the camera only to HTTPS pages: use `--lan` (see above) |

Files: `docker-compose.yml` is the stack. `docker-compose-override/` holds the optional add-ons: `gpu.yml` (NVIDIA), `cpu.yml` (force
the CPU voice), `lan-https.yml` and `native-tts.yml`. `scripts/autodetect.py` does the machine check. `start.sh` is the one launcher
for every system.
