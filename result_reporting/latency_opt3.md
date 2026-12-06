# Latency opt3 — Live / Start–Stop / Upload, web + mobile (2026-12-03)

Goal: faster end-to-end without any change to sign recognition accuracy or TTS quality (no NFE cut, no thread-count change, hand extractor untouched).

## Result (measured, real Chrome + fake camera, RTX 2050 laptop)

| What | Before | After | Change |
|---|---|---|---|
| Start–Stop: click "แปลท่าที่บันทึก" → result (p50, 8 takes, 0.7 s between ■ and the button) | 0.53 s | 0.00 s | **−0.53 s** (request starts 100 ms after ■; identical request, used 8/8) |
| Start–Stop: click → voice starts (p50) | 0.55 s | 0.04 s | **−0.5 s** |
| Live: hands down → early request sent (p50) | 0.98 s | 0.83 s | −0.15 s (checked every frame, before MediaPipe) |
| TTS, a new sentence via the service `/v1/speak` (p50, 20 sentences, male + female/auto-emotion) | 1,196 ms | 862 ms | **−0.33 s / −28 %** (every mode, web + mobile) |
| TTS quality gate, 256 clips, same seeds, Whisper-th-medium CER | eager | compiled | CER 0.043 = 0.043 (seed 1000); the other differences are ASR noise (a Whisper hallucination on a 0.92 s clip, มั้ย/ไหม spelling); identical durations; DiT rel. diff vs eager 0.2–0.4 % |
| Sign recognition | — | — | **unchanged code** (sign-api not rebuilt); mobile-format gzip replay of 5 saved requests: same words 5/5 |

Live result time (≈2.1–2.3 s after hands down) is dominated by server compute under Chrome's CPU contention (tagger + spotting ≈ 1.1–1.3 s, ~1.6× the no-browser time). That part was not changed: every candidate (thread counts) changed outputs in the golden check.

## Changes (each has a one-variable rollback)

1. **Web Start–Stop early request** — `webapp/web/lib/useSignEngine.ts`, `lib/api.ts` (`translateBody` shared). After ■, 100 ms later (face crops of the last frames are in), the exact request the button would send is started, plus the voice prefetch. The button reuses it only if frames, baseline and the whole request body are identical; otherwise it is aborted and sent as before. `?spec=0` = old behaviour.
2. **Web Live**: the early-request trigger also runs at the top of each frame loop (before detection), so a slow MediaPipe frame no longer delays it. Same frames / same rules.
3. **TTS torch.compile** — `webapp/tts/app.py`, `Dockerfile` (+gcc), `docker-compose.yml`. The DiT is compiled in a background thread *after* ready (start-up unchanged: ready in 25 s), from the warm-up's real inputs, checked against eager, then swapped in between two requests; an unseen shape afterwards runs eager (no stall). Kernels are cached on the model-cache volume (`/cache/models/inductor-tts`, 37 MB): swap 161 s after ready the first time, 38 s afterwards. Rollback: `SPEECH_COMPILE=0 docker compose up -d tts`.

## Tried / not shipped

- ORT no-spin for the lmenc session: golden 0 diffs but no measurable gain → reverted.
- OpenBLAS / ORT thread counts: faster in places, but change outputs (1–11 golden diffs) → rejected.
- Mobile Start–Stop early request: the app sends on ■ already (no second button) → nothing to gain. Live early trigger is per frame there too.

## Mobile fps — diagnosis + recommendation (not changed)

- **iPhone (2–3 fps)**: MediaPipe creates its own OffscreenCanvas in a worker only when it recognises Safari ≥ 17 by `Version/NN` in the user agent; otherwise it calls `document.createElement` → "Can't find variable: document" (iOS < 17, LINE / Chrome-for-iOS in-app browsers) → the page falls back to MediaPipe on the main thread. Fix: pass `canvas: new OffscreenCanvas(1, 1)` to `createFromOptions` inside `public/workers/holistic.worker.js` when `document` is undefined (identical to what MediaPipe does itself on Chrome; keep fill off on iOS as today). **Not applied**: that file also holds the hand fill/recovery code (owner rule: don't touch the hand extractor) and auto-mode blocked the edit — owner decision.
- **Android**: per frame copy → detect → face crop → preview draw run serially on one thread; detect (Holistic + hand fill) dominates, so pipelining the draw would gain little; not changed (no device here to measure).

## Tests done

Real visible Chrome with fake camera (`/sign/live`, `/sign` Start–Stop A/B in the same build via `?spec=0`), no console errors; TTS service A/B (`SPEECH_COMPILE=0` vs default, same sentences); Whisper CER gate (256 clips); mobile request format (gzip `/api/v1/translate/stream` + `/tts/v1/speak`) replayed from saved phone/web requests. Not done: a physical phone / emulator (none on this machine) — the mobile client code is unchanged, its gains come from the server (TTS).

Note: the "face branch live failed or timed out" log lines in sign-api predate this work (seen since container start).
