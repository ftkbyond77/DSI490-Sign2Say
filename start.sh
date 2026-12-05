#!/bin/sh
# ThaiSLM web demo — one launcher for every system: macOS, Linux, Windows (Git Bash or WSL). Detects what this machine's Docker can use (NVIDIA GPU or not,
# CPU architecture, CPUs, memory, disk) → writes docker-compose.override.yml (scripts/autodetect.py) → docker compose up --build.
#   ./start.sh                     build + start in the foreground (Ctrl-C stops); then open http://localhost:8080
#   ./start.sh -d                  … in the background (any `docker compose up` option works: -d, --no-build, a service name …)
#   ./start.sh --detect            only detect + write the override (plain `docker compose up --build` then uses it)
#   ./start.sh --lan               + HTTPS on the local network (docker-compose-override/lan-https.yml; certificates: python scripts/lan_https.py)
#   ./start.sh --native-tts        tts runs natively on this machine (TTS-Lab/run_tts_native.sh: the v4 voice on the Mac CPU, slow)
#   THAISLM_GPU=0 ./start.sh       force the CPU voice (1 = force the NVIDIA GPU)
set -eu
cd "$(dirname "$0")"
PROBE_IMAGE=python:3.11-slim-bookworm      # also a base image of the stack, so pulling it is not wasted

say() { printf '[thaislm] %s\n' "$*"; }
if ! command -v docker >/dev/null 2>&1; then
  say "Docker is not installed: https://docs.docker.com/get-docker/ (macOS / Windows: Docker Desktop)"; exit 1
fi
if ! docker info >/dev/null 2>&1; then
  say "Docker is not running (start Docker Desktop / the docker service) and try again"; exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  say "Docker Compose v2 is needed ('docker compose', not the old 'docker-compose'): update Docker / install docker-compose-plugin"; exit 1
fi

# the launcher's own containers run on Docker's native platform (a locally cached image of another architecture would be emulated
# and report the wrong CPU type)
ARCH="$(docker version --format '{{.Server.Arch}}' 2>/dev/null || true)"; PLAT="linux/${ARCH:-amd64}"
case "$(uname -s)" in Darwin) HOST=mac ;; Linux) HOST=linux ;; MINGW*|MSYS*|CYGWIN*) HOST=windows ;; *) HOST=other ;; esac
# the repository folder as Docker must see it. Windows shells (Git Bash / MSYS / Cygwin) rewrite Unix-looking arguments such as /w into
# Windows paths before Docker sees them → switch that off and hand Docker a Windows path (WSL counts as Linux and needs nothing).
HERE="$PWD"
if [ "$HOST" = windows ]; then
  export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
  HERE="$(pwd -W 2>/dev/null || cygpath -m "$PWD" 2>/dev/null || echo "$PWD")"
fi

DETECT_ONLY=0; EXTRA=""; ARGS=""
for a in "$@"; do
  case "$a" in
    --detect) DETECT_ONLY=1 ;;
    --lan) EXTRA="$EXTRA -f docker-compose-override/lan-https.yml" ;;
    --native-tts) EXTRA="$EXTRA -f docker-compose-override/native-tts.yml" ;;
    *) ARGS="$ARGS '$(printf %s "$a" | sed "s/'/'\\\\''/g")'" ;;
  esac
done

# 1. can Docker hand an NVIDIA GPU to a container? (the exact check `up` would fail on; no GPU → fails in about a second)
GPU=0
if [ "${THAISLM_GPU:-auto}" = "0" ]; then :
elif [ "$HOST" = mac ]; then :                       # no NVIDIA GPUs on Macs (Docker cannot use the Apple GPU)
else
  docker pull -q --platform "$PLAT" "$PROBE_IMAGE" >/dev/null 2>&1 || true
  if docker run --rm --platform "$PLAT" --gpus all "$PROBE_IMAGE" true >/dev/null 2>&1; then GPU=1; fi
fi

# 2. measure what the containers will get + write docker-compose.override.yml (inside a container: no Python needed on this machine)
docker run --rm --platform "$PLAT" -v "$HERE:/w" -w /w -e THAISLM_GPU="${THAISLM_GPU:-auto}" "$PROBE_IMAGE" \
  python -I scripts/autodetect.py --root /w --gpu "$GPU" --host-os "$HOST" --write || [ $? -eq 3 ]

[ "$DETECT_ONLY" = 1 ] && { say "detect only: start with  docker compose up --build"; exit 0; }

# 3. start (with -f files the override is not merged by itself → name it)
if [ -n "$EXTRA" ]; then
  FILES="-f docker-compose.yml"; [ -f docker-compose.override.yml ] && FILES="$FILES -f docker-compose.override.yml"
  eval "set -- $FILES $EXTRA up --build $ARGS"
else
  eval "set -- up --build $ARGS"
fi
say "docker compose $*"
say "the site opens at http://localhost:8080 as soon as 'web' runs; each feature turns on when its service is ready"
exec docker compose "$@"
