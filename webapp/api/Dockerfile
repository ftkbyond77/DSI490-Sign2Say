# ThaiSLM sign-api (build context = repository root, see docker-compose.yml)
# Go front door (webapp/api/go): request routing, JSON → tensors, a pool of warm Python inference workers, supervisor + health.
# Static binary, no CGO; the recognition stays the Python pipeline below. Rollback without a rebuild: SIGN_FRONT=python.
FROM golang:1.25-alpine AS front
WORKDIR /src
COPY webapp/api/go/go.mod webapp/api/go/go.sum ./
RUN go mod download
COPY webapp/api/go/*.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /signfront .

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY webapp/api/requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt
# MediaPipe Holistic model (same file as models/<name>-model/mediapipe/ and the browser) for server-side video extraction
ENV MP_HOLISTIC_MODEL=/app/models/mediapipe/holistic_landmarker.task
COPY modules /app/modules
COPY webapp/api/app.py /app/app.py
COPY webapp/api/request_cache.py /app/request_cache.py
COPY webapp/api/worker.py /app/worker.py
COPY --from=front /signfront /app/signfront
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --start-interval=2s CMD curl -fs http://localhost:8000/v1/health || exit 1
# SIGN_FRONT=go (default): Go on :8000 + SIGN_WORKERS Python workers; SIGN_FRONT=python: exactly the old `uvicorn app:app` on :8000
CMD ["/app/signfront"]
