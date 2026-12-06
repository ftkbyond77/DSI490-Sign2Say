# Go front door — adoption v1 (real test, 2026-12-01)

Follow-up to `go_benchmark.pdf`. Only the parts that measured **positive** were adopted; ORT-in-Go (path A) and the goccy
parser (no gain) were left out. Recognition stays the same Python pipeline.

## What was adopted
| Part | Where | Why (measured) |
|---|---|---|
| Go HTTP/WS front door + `fastjson` → binary tensors | `webapp/api/go/main.go` | front-door parse 6.9 → 3.8 ms p50 |
| Pool of warm Python workers, least-loaded routing (live WS = load) | `main.go` + `webapp/api/worker.py` | 3 users at once: throughput +22 %, p50 −0.9 s (2 workers) |
| Supervisor (auto-restart) + health monitor (3 misses) | `main.go` | a crashed worker restarts inside the container; with 2 workers only in-flight requests fail |
| Worker memory cap `MALLOC_ARENA_MAX=2` + idle-recycle above an RSS limit | `main.go` | full stack: old 4.3 GB OOM-killed vs Go 3.6 GB completed |
| Memory-aware auto sizing (`SIGN_WORKERS` empty = auto) | `main.go` | 7.5 GB laptop → 1 worker (2 need ≈ 5.6 GB) |
| Rollback `SIGN_FRONT=python` = the exact old `uvicorn app:app` | `Dockerfile`, `docker-compose.yml` | one variable |

## Accuracy (must be identical)
- Tensors handed to the model: **71/71 utterances byte-identical** to `from_browser`, whole-utterance and per-frame live (`scripts/latency_opt/go_front_tensors.py`).
- API responses (71 utterances, translate + stream + face): **0 recognition differences**. The single diff was the OpenAI sentence layer falling back to rules on one call in each run (external LLM timing), not words.
- Real Chrome live: words vary run-to-run from camera timing on **both** stacks (old agrees with itself 8/14, Go 7/14, cross 29/56) → no Go effect. Start-Stop and mobile: same sentences.

## Latency (paired, old vs Go with auto = 1 worker; reverse services stopped for both)
| Path | Old | Go | Paired diff |
|---|---|---|---|
| API translate (71, p50) | 0.964 s | 0.903 s | −14 ms |
| API stream (71, p50) | 0.948 s | 0.845 s | −36 ms |
| Gateway e2e text-on-screen p50 (2 rounds) | 1.785 / 1.773 s | 1.747 / 1.779 s | ≈ 0 |
| Chrome live — text after hands down | 2.31 s | 2.16 s | −0.13 s |
| Chrome live — voice starts | 3.66 s | 3.45 s | −0.22 s |
| Chrome Start-Stop — text / voice | 1.46 / 3.79 s | 1.53 / 3.85 s | −0.02 / −0.00 s (paired) |
| Mobile video Start-Stop (10 clips × 2, warm passes) | 18.8–25.6 s | 18.6–24.3 s | ≈ 0 (first old pass was a cold outlier) |

## Concurrency (3 users, 71 utterances, /translate/stream with face)
| Setup | Throughput | p50 / p90 | Memory |
|---|---|---|---|
| Old | 0.851 / 0.874 req/s | 3.40 / 4.66 s · 3.27 / 4.77 s | 3.6 GB |
| Go, 1 worker (auto here) | 0.874 / 0.872 req/s | 3.35 / 4.39 s · 3.26 / 4.58 s | 3.4 GB |
| Go, 2 workers (`SIGN_WORKERS=2`) | 1.056 / 1.067 / 1.048 req/s (one 0.849 outlier) | ≈ 2.25–2.77 / 4.2–5.3 s | 5.6 GB |

With 1 user: old 1.15 s, Go 1.14 s p50 — no cost.

## Robustness (kill worker 0 with `kill -9` while 3 users send)
- **2 workers:** 69/71 OK. Only the 2 in-flight requests failed; worker 0 restarted (`restarts: 1`); the other worker kept serving.
- **1 worker:** requests during the ≈ 8–10 s reload answer `503 {"detail":"starting"}` (the web screens retry on 503). The worker restarts in-container instead of the whole container being restarted, as before.

## How to use
- Default `docker compose up` = Go front door, auto worker count. State: `GET /api/v1/front`.
- More users on a bigger machine: `SIGN_WORKERS=2` (≈ 3.5 GB per worker).
- Rollback: `SIGN_FRONT=python docker compose up`.
