# ThaiSLM — Phase 4 · Latency Optimization (opt2): Start-up, Model Lifecycle, Browser Initialisation

วันที่ 30 พ.ย. 2026 · branch `main` (ฐาน `234b832`) · prompt: `prompt/phase4/latency_opt2.md`
เครื่องวัด: Windows 11, AMD Ryzen 5 7535HS (6C/12T), RTX 2050 4 GB (+ AMD Radeon iGPU ที่ Chrome ใช้), Docker Desktop · ค่าใช้จ่าย cloud: **$0** (ไม่แตะ GCP / Modal / S3 push)
ฐานเปรียบเทียบ: image เดิมของ `234b832` (tag `:opt1`) + `tts.py` ของ HEAD — รันสลับกับของใหม่ **ในวันเดียวกัน เครื่องเดียวกัน วิธีวัดเดียวกัน**

## 0. สรุปหนึ่งหน้า

**กฎเหล็ก:** ไม่แตะ Sign Recognition / Face / extractor (รวม hand fill ที่แก้ไปแล้ว) · TTS คง NFE 12 · ทุกอย่างที่เปลี่ยนเป็น **การเริ่มต้นระบบ / การจัดเก็บไฟล์ / ลำดับการโหลด** และพิสูจน์ว่าผลเหมือนเดิม

| สถานการณ์ | เดิม | opt2 | ผลต่อความถูกต้อง |
|---|---|---|---|
| **TTS พร้อมหลัง `compose up`** (3 รอบ) | 92.7 / 82.5 / 79.6 s | **29.3 / 21.0 / 19.2 s** | weight + buffer 366/366 bit-identical · เสียง neutral 12/12 bit-identical |
| TTS พร้อม — รอบแรกสุดที่ volume ยังว่าง (copy + SHA-256 ครั้งเดียว) | — | 47.1 s | ครั้งเดียวต่อ version ของโมเดล |
| **sign-api พร้อมหลัง `compose up`** | 14.7 / 16.2 / 14.9 s | **10.3 / 6.8 / 7.0 s** | golden 72/72 **0 ความต่าง** |
| /v1/face ครั้งแรก (12 crops) ทันทีที่ sign-api พร้อม | 1,029 / 721 / 741 ms | **668 / 521 / 629 ms** (≤ 0.7 s ทุกรอบ) | face summary เหมือนกัน 71/71 |
| /translate ครั้งแรก | 1,177 / 1,001 / 1,017 ms | **762 / 654 / 665 ms** | ผล sign เหมือนกัน |
| TTS warm call / speak ครั้งแรกหลังพร้อม | 261–373 / 1,468–1,490 ms | **91–103 / 1,255–1,323 ms** | — |
| Chrome: MediaPipe พร้อม เมื่อกลับมาหลังว่าง > 30 นาที (5 ครั้ง) | 2.08–2.14 s (ปกติ 1.24–1.52) → **เสีย 0.6–0.9 s**; GPU cache เย็น ≈ 10 s (รายงาน e2e-time2) | **1.19–1.29 s** = เท่ากับเปิดปกติ (**0 s** ที่เสียไปกับการลอง GPU เต็ม) | extraction ไม่แตะ |
| Warm E2E ผ่าน gateway (71 utterance, ชุดเดียวกัน) | /translate p50 0.89 s | 0.78 s (sign compute เดิม → ถือว่า noise) | **0 ความต่าง** ใน words/status/p/sentence/face/คำที่พูด |
| Chrome จริง โหมดสด (12 utterance, คลิปเดียวกัน) | ข้อความ p50/p90 4.33/6.26 s · เสียง 4.97/7.57 s (2 utterance ไม่มีผล) | ข้อความ 4.49/5.58 s · เสียง 4.68/6.19 s (12/12 มีผล) | ไม่ถดถอย (warm path ไม่ได้เปลี่ยน) |
| TTS warm ต่อประโยค (60 clip, NFE 12) | p50 1,227 ms | p50 1,278 ms | เท่าเดิม (sampler ไม่ได้แตะ) |

![cold start](figures_opt2/cold_start.png)

**ข้อค้นพบใหม่ 4 ข้อ**
1. **TTS ช้าตอนเริ่มเพราะ safetensors ใช้ mmap** — อ่านไฟล์ 643 MB แบบต่อเนื่องจาก bind mount ใช้ 4.5–5.2 s แต่ load ผ่าน mmap (page fault ทีละหน้าผ่าน file-sharing ของ Docker Desktop) ใช้ 39–54 s · จาก Docker volume ใช้ 0.25 s
2. **f5-tts import ลาก "training stack" มาด้วย** — `f5_tts.infer.utils_infer` → Trainer (wandb / datasets / matplotlib) + `transformers.pipeline` (torchvision / torch._dynamo) + `librosa.filters` (scipy.signal) — ~20 s ที่ inference ไม่ใช้เลย → เหลือ ~4 s
3. **การสร้าง DiT 337M พารามิเตอร์แบบสุ่มค่าเริ่มต้นแล้วโยนทิ้ง** ใช้ 5.3 s (CPU) + copy fp32 ขึ้น GPU 2.1 s — ทุกพารามิเตอร์ถูกเขียนทับด้วย checkpoint (strict) → ข้ามการสุ่ม, cast fp16 ก่อนย้าย → bit-identical
4. **face request แรกช้าเพราะ CPU ถูกแย่ง ไม่ใช่เพราะ face model เริ่มช้า** — ใน process เดี่ยว ครั้งแรก 718 ms vs warm 597 ms, ไม่มี "first-shape penalty" ที่ batch 1–16 (warm-up 1/16 หรือ 1,2,4,8 ไม่ต่าง) → ต้นเหตุคือ TTS เผา CPU 60–85 s ข้าง ๆ → แก้ที่ TTS แล้ว face ครั้งแรก ≤ 0.7 s เอง

## 1. Phase 0 — Baseline ที่ทำซ้ำได้

| รายการ | ค่าที่ยืนยัน |
|---|---|
| commit | `234b832` (optimized: e2e latency v1) — สอดคล้องกับ end-to-end-time2.pdf |
| TTS NFE | **12** (`models/Speech-model-v4-TTS/config.json` `default_nfe` 12; `SPEECH_NFE=0` = ใช้ค่าใน config) |
| Sway | −1 (`default_sway`) · EPSS on · cfg_until 1.0 |
| Emotion mix | **ปิดทั้งเดิมและใหม่** — 16 คลิป THAI-SER (`TTS-Lab/emo_ref/refs_final/*.flac`) ไม่อยู่ในเครื่องนี้ → plain v4 (ตรงกับ memory ของ merge v12) |
| Face | `face-model-ravhead-v1`, FACE_THREADS 2, FACE_CACHE 1024, warm-up 1 + 16 crops |
| ORT | ORT_THREADS auto, encoder GCN MatMul rewrite on (`THAISLM_ENC_MM=1`) |
| Browser | worker v5, hand fill on (ไม่แตะ), set-up memory 30 นาที |
| Golden (host) | ไฟล์เก่า `sign_golden.json` ต่าง 14/72 ที่หลักที่ 6 ของ p (สภาพแวดล้อมเก่า) → **บันทึก golden ใหม่ที่ HEAD** แล้ว check ซ้ำ = **0 ความต่าง** (deterministic) → ใช้เป็น gate |
| Golden (docker) | บันทึกด้วย image เดิม (`:opt1`) 72 utterance → gate ของ container |

## 2. Root-cause analysis (วัดเองก่อนแก้)

**TTS (เดิม 80–93 s จนพร้อม)**

| ขั้น | เวลา | สาเหตุจริง |
|---|---|---|
| โหลด DiT checkpoint | 39–54 s | `safetensors.load_file(device="cuda")` = mmap → page fault ผ่าน bind mount (อ่านต่อเนื่องแค่ 5 s; จาก volume 0.25 s) |
| import torch / f5-tts | ~21 s | `-X importtime`: utils_infer 11 s (transformers.pipelines → torchvision → _dynamo 3.3 s, Trainer → wandb/datasets 1.4 s, matplotlib 0.8 s) + librosa.filters → scipy.signal 5 s |
| สร้างโมเดล | ~7 s | random init 337M param บน CPU 5.3 s + `.to(cuda)` fp32 2.1 s (ซ่อนอยู่ใน "load") |
| Vocos | ~4 s | HF Hub request + CUDA init 0.95 s |
| warm-up | ~6–9 s | 3 ประโยค (male, female, happy) — **คงไว้**: plain v4 ไม่ fix seed → ลำดับ warm-up กำหนดสถานะ RNG ของ GPU → เสียงเหมือนเดิม |
| MMS fallback | 3.5 s | โหลดก่อนพร้อม ทั้งที่ใช้เฉพาะตอน GPU ล้ม และแย่ง CPU กับ sign-api ตอน start |

**sign-api (เดิม 14–16 s)** — cProfile ใน container: `SignPipeline` init 11.3 s โดย **อ่านไฟล์ผ่าน bind mount 5.0 s** (onnx 3.3 s + npz 1.7 s), onnx parse + GCN rewrite + serialize 1.4 s, สร้าง ORT session 4 ตัว 3.3 s

**Browser** — worker จำ set-up ที่ใช้ได้ (GPU+CPU) แค่ 30 นาที → หลังจากนั้นลอง "GPU เต็ม" (มี blendshapes) ใหม่ ซึ่งล้มเหลวบนเครื่องนี้เสมอ: GPU shader cache เย็น ≈ 10.2 s, cache อุ่น ≈ 0.6–0.9 s

## 3. สิ่งที่ทำ (ทีละการเปลี่ยนแปลง, แต่ละอันมี rollback)

### 3.1 Model cache volume — `modules/model_sync.py` (ใหม่) + `docker-compose.yml`

- volume `model-cache` (ประกาศใน compose, **เติมเองตอน start ครั้งแรก**, ไม่ต้อง setup) — tts และ sign-api โหลดโมเดลจาก **สำเนาที่ตรวจแล้ว** บน volume; โฟลเดอร์ที่ mount (`./models/...`) ยังเป็น source of truth
- key = hash ของ (path, size, mtime) ทุกไฟล์ → โฟลเดอร์ไม่เปลี่ยน = stat ไม่กี่ครั้ง (0.05 s) · เปลี่ยนบางไฟล์ = copy เฉพาะไฟล์นั้น ไฟล์อื่น hard-link (แก้ `tts.py` → sync 0.1 s)
- integrity: SHA-256 ตอนอ่านจาก source + อ่านกลับจาก volume ต้องตรงกัน, เขียนใน temp แล้ว rename (ไม่มีสำเนาครึ่ง ๆ), เก็บ SHA-256 ใน `.sync.json`, lock ไฟล์ (รองรับ `--scale sign-api=N`), เก็บ 2 version ล่าสุด
- มีปัญหาอะไร (ไม่มี volume / disk เต็ม / read-only) → โหลดจากโฟลเดอร์ที่ mount ตรง ๆ แบบเดิม
- **rollback:** `MODEL_CACHE= docker compose up` · ล้าง cache: `docker volume rm thaislm_model-cache`

**ทางเลือกที่ทดลอง (ตามที่ prompt เสนอ 3 ทาง)**

| วิธี | load checkpoint | ข้อดี / ข้อเสียสำหรับ production | เลือก |
|---|---|---|---|
| bind mount (เดิม) | 39–54 s (mmap) | — | |
| A. named volume (self-populating) | 0.25 s อ่าน · 4.2 s load (ครั้งเดียว ไม่ warm) | ไม่ต้อง rebuild เมื่อเปลี่ยนโมเดล, rollback ตัวแปรเดียวเหมือนเดิม, ใช้ได้ทุก host (Linux / Mac / Windows / server ใหม่) | ✅ |
| B. bake ลง image | 2.7 s load | image +0.65 GB (10.2 GB), rebuild ~30 s ทุกครั้งที่เปลี่ยนโมเดล, `SPEECH_MODEL_DIR` rollback ใช้ไม่ได้ | |
| C. WSL2 filesystem | — (ไม่วัด) | ผูกกับ Windows dev machine → ใช้ไม่ได้เมื่อ deploy environment ใหม่ | ✗ |

A กับ B เร็วระดับเดียวกัน (ต่างกันไม่กี่วินาทีจาก 1 sample) → เลือก A เพราะ config ง่ายและไม่ผูกกับ environment

### 3.2 TTS loader — `models/Speech-model-v4-TTS/tts.py`

- **lean import** (`_f5`): โหลดเฉพาะ `DiT`, `CFM`, `utils` (package `f5_tts.model` โดยไม่รัน `__init__` ที่ import Trainer), ใช้สำเนาของ `load_checkpoint / load_model / preprocess_ref_audio_text` (f5-tts 1.1.22 code เดียวกัน), `librosa.filters` เป็น proxy ที่โหลดของจริงเมื่อถูกใช้ (ใช้แค่ BigVGAN mel — โมเดลนี้ใช้ Vocos) — ปัญหาใด ๆ → import เต็มแบบเดิมอัตโนมัติ · rollback `F5_LEAN=0`
- **Vocos จาก cache ในเครื่องก่อน** (`local_files_only=True`, ออนไลน์เฉพาะเมื่อไม่มีไฟล์) — ไม่มี HF Hub request ตอน start
- **no-init construction**: ข้าม `torch.nn.init.*` ตอนสร้างโมเดล (ทุก param ถูก strict-load ทับ), cast fp16 บน CPU ก่อนย้ายขึ้น GPU (IEEE rounding เดียวกัน) · rollback `F5_FAST_INIT=0`
- **ตรวจ:** โหลดทั้ง 2 วิธีใน process เดียว → **366/366 tensor (param + buffer รวม non-persistent: mel fb, freqs_cis, inv_freq) bit-identical**

### 3.3 TTS lifecycle — `webapp/tts/app.py`, `webapp/tts/Dockerfile`

```
container start → [syncing] model cache → [loading] import + model → [warming] 3 ประโยคเดิม → [ready] → (20 s ต่อมา, background) MMS fallback
```
- server ตอบทันทีตั้งแต่วินาทีแรก (โหลดใน thread) — `GET /health/live` 200 ตลอด · `GET /health/ready` 200 เมื่อโหลด + warm-up เสร็จ, ไม่งั้น 503 `{"detail":"starting","state":"loading","seconds_in_state":…}` + `Retry-After`
- `/v1/speak` ระหว่าง start: **รอได้สูงสุด `SPEECH_READY_WAIT_S` (15 s) และรอพร้อมกันได้ไม่เกิน `SPEECH_READY_QUEUE` (4)** → เกินนั้นได้ 503 ที่อธิบายสถานะ (ไม่มี queue ไม่จำกัด) · `/v1/warm` ระหว่าง start ตอบ `{"ok":false,"reason":"starting"}`
- Docker HEALTHCHECK → `/health/ready` (เดิม `/v1/health`) · `/v1/health` ยังอยู่ (+ `startup_s` แต่ละขั้น)
- MMS: ไม่มี GPU → โหลด **ก่อน** ready (เป็นเสียงหลัก) · มี GPU → โหลดหลัง ready + 20 s ใน background (`SPEECH_MMS_DELAY_S`, ปิดได้ `SPEECH_MMS_PRELOAD=0`); ถ้า GPU ล้มก่อนนั้น request นั้นโหลด MMS เอง (fallback ยังตอบเสมอ)
- warm-up: plain v4 ทำ 3 ประโยคเดิมเหมือนเดิม; ถ้า emotion mix เปิด → warm ผ่าน mix + **reference conditioning cache** (ทุก reference voice ถูก trim / resample / ขึ้น GPU ตอน start, import Praat) และข้าม plain warm-up (ใช้ `SPEECH_WARM_PLAIN=1` ได้)
- gateway (nginx OSS ไม่มี active health check) ไม่ต้องแก้: TTS เองไม่รับงานก่อน ready และตอบสถานะที่อธิบายได้ — หน้าเว็บ retry อยู่แล้ว

![tts stages](figures_opt2/tts_startup_stages.png)

ขั้นของ TTS (log จริง, รอบ 3): sync 0.06 s · loading 10.1 s · warming 5.3 s → ready 19.2 s นับจาก `compose up`

### 3.4 sign-api — `webapp/api/app.py`, `modules/runtime.py`

- โฟลเดอร์ sign model (696 MB) และ face-fer (45 MB) อ่านจาก model cache volume
- **cache ของ GCN MatMul rewrite**: rewrite ครั้งแรกแล้วบันทึก `onnx/.derived/encoder.gcnmm-<key>.onnx` (key = ขนาด + mtime ของ source, version ของ rewrite, version ของ onnx) — **ไม่** ใช้ `optimized_model_filepath` ของ ORT (ผูกกับ EP/hardware) → ORT ได้ bytes เดิม ทำ optimization ตอน load เหมือนเดิม · ตรวจ: ไฟล์ที่บันทึก == `SerializeToString()` ของ rewrite ใหม่ **byte-identical (367,924,386 bytes)** · rollback `THAISLM_ENC_CACHE=0`
- `/health/live`, `/health/ready` (sign-api โหลด + warm-up ใน start-up ของ server อยู่แล้ว: port เปิดเมื่อพร้อม)
- ไม่ lazy-load อะไรบน critical path (encoder / tagger / spotting / decoder / vocab / grammar โหลดก่อนพร้อมเหมือนเดิม) — สิ่งที่หายไปคือเวลาอ่านไฟล์ ไม่ใช่การเลื่อนงานไปให้ผู้ใช้คนแรก

### 3.5 Browser — `webapp/web/lib/mpProfile.ts` (ใหม่), `lib/detector.ts`, `lib/holistic.ts`

- **hardware profile ถาวร**: `{key, setup, at}` ใน localStorage `thaislm.mp.profile`; key = `holistic-1.0.1/worker-5 | Chrome/<major> | platform | WebGL renderer` → set-up ที่ **ใช้ได้** (GPU / GPU+CPU) จำถาวร; ผลที่เป็น CPU อย่างเดียว (มักเป็นปัญหาชั่วคราว) ยังหมดอายุ 30 นาทีเหมือนเดิม
- retry เมื่อ: browser version / GPU driver (renderer) / pipeline version เปลี่ยน, set-up ที่จำไว้ใช้ไม่ได้ตอน init, หรือผู้ใช้ reset (`?mpreset=1` บนหน้ากล้องใดก็ได้ หรือ `thaislmResetHardware()` ใน console)
- **ไม่แตะ extraction** (Holistic / hand fill / recovery / face) — เปลี่ยนแค่ "set-up ไหนลองก่อน" ตามที่ผู้ใช้กำชับ
- asset cache: gateway ตั้ง `Cache-Control: max-age=604800` ให้ `/mediapipe/` และ `/models/` อยู่แล้ว (WASM + model 26 MB ไม่โหลดซ้ำ) และ worker มี `?v=5` — ไม่เปลี่ยน (เพิ่ม Service Worker ไม่คุ้มความเสี่ยง version ไม่ตรง)

### 3.6 Face first request

วัดก่อนแก้ (process เดียว, image จริง, B2 260 px, 2 threads): ครั้งแรก 12 crops 718 ms vs warm 597 ms; batch 1–16 ~45–55 ms/crop ทุกขนาด; สูตร warm-up "1+16" กับ "1,2,4,8" ไม่ทำให้ครั้งแรกเร็วขึ้น → **ไม่เปลี่ยน warm-up / thread / batch ของ face** (output ไม่แตะ) · ความช้าใน stack มาจาก CPU ที่ TTS ใช้ตอน start → หลัง opt2 face ครั้งแรก 521–668 ms (เดิม 721–1,029 ms, เคยเกินเส้นตาย 1.5 s ในรายงาน e2e-time2)

### 3.7 สิ่งที่ตรวจแล้ว **ไม่ทำ** (และเหตุผล)

| ไอเดีย | ผล / เหตุผล |
|---|---|
| ORT optimized graph (`optimized_model_filepath`) | ผูก EP/hardware/ORT version, ประหยัดได้ ~1 s → ใช้ cache ของ rewrite ที่ exact แทน |
| ลด warm-up TTS (plain v4) | plain v4 ไม่ fix seed: ลำดับ warm-up กำหนด RNG ของ GPU → เปลี่ยนแล้วเสียงของ request แรก ๆ ไม่เหมือนเดิม |
| Reference conditioning cache ใน CFM (mel ของ reference) | ต้องแก้ `CFM.sample` ของ f5-tts; mel ของ ref ~ms บน GPU — ไม่คุ้ม |
| CPU↔GPU sync ใน ODE loop | อ่านโค้ดแล้ว: step function `fn(t, x)` ของ `CFM.sample` (f5-tts 1.1.22) ไม่มี `.item()` / `.cpu()` / synchronize — มีแค่ transformer + chunk + บวก; `float(tk)` ใน `tts._sample` อยู่เฉพาะ path `cfg_until < 1` ที่ปิดอยู่; sync จริงมีครั้งเดียวต่อประโยค (`torch.cuda.synchronize` ก่อน vocoder) → ไม่มีอะไรให้ตัด (ไม่ได้ profile ด้วย nsys) |
| บังคับ GPU clock สูง | ไม่ทำตามคำแนะนำ prompt (ความร้อน/พลังงาน) — `/v1/warm` ของ opt1 ยังทำหน้าที่ |
| ลด tail 0.8 s / end rule 1.5 s / FPS / threshold | ห้ามตามกฎเหล็ก |

## 4. Quality gates (กฎเหล็ก)

| Gate | ผล |
|---|---|
| Sign golden ใน container ใหม่ (model จาก volume + encoder จาก cache ของ rewrite) vs image เดิม | **72/72, 0 ความต่าง** (คำ, สถานะ, p, t0/t1, top-3, ประโยค, อารมณ์) |
| Encoder ที่ cache vs rewrite ใหม่ | byte-identical |
| Stack E2E 71 utterance (ชุดเดียวกัน, มี face crops + live face calls) | words/status/p/sentence **0 ต่าง**, face summary **0 ต่าง**, ข้อความ+อารมณ์ที่ส่งให้ TTS **0 ต่าง** |
| TTS model weights/buffers (ใหม่ vs f5 เดิม) | 366/366 bit-identical |
| TTS เสียง (seed เดียวกัน, 60 clip = 2 เสียง × 5 อารมณ์ × 6 ประโยค, NFE 12) | neutral **12/12 bit-identical**; อารมณ์ (happy/sad/angry/surprise) ต่างกัน **เท่ากับ** ที่โค้ดใหม่รัน 2 ครั้งต่างกันเอง (RMS ratio ~0.02–0.12 ทั้งคู่) → ความไม่ deterministic เดิมของชั้น emotion (tag interpolation/PSOLA บน GPU) ไม่ใช่จาก opt2 |
| NFE | 12 (ไม่เปลี่ยน) |
| Hand extractor | ไม่แตะไฟล์ใดเลย (`hand_recovery.py`, worker, `pipeline.prune_filled_hands`) |

## 5. Benchmark รายสถานการณ์ (prompt Phase 7)

| # | สถานการณ์ | เดิม | opt2 |
|---|---|---|---|
| 1 | Fresh start หลัง reboot | ไม่ได้ reboot ระหว่างงาน (ไม่สั่ง reboot เครื่องผู้ใช้) — ใกล้เคียงสุด: รอบแรกหลัง build / volume ว่าง | TTS 47.1 s, sign 22.5 s (copy+verify ครั้งเดียว 9.2 + 9.5 s) |
| 2 | Docker restart (file cache อุ่น) | TTS 79.6–92.7 s · sign 14.7–16.2 s | **TTS 19.2–29.3 s · sign 6.8–10.3 s** |
| 3 | Request แรกหลังพร้อม | face 721–1,029 · translate 1,001–1,177 · TTS warm 261–373 · speak 1,468–1,490 ms | face 521–668 · translate 654–762 · warm 91–103 · speak 1,255–1,323 ms |
| 4 | Warm request (gateway, 71 utt.) | translate p50/p90 0.89/2.16 s · speak (60 clip) p50 1.23 s | 0.78/1.82 s · 1.28 s |
| 5 | Browser เปิดครั้งแรก (profile ใหม่) | 31.2 s (ครั้งนี้; รายงานเดิม 15.6 s) | 14.4 s — ยังต้องทดสอบ set-up ครั้งแรก (ตั้งใจ) |
| 6 | Browser เปิดครั้งถัดไป | 1.24–1.52 s | 1.21–1.41 s |
| 7 | Browser หลังว่าง > 30 นาที | 2.08–2.14 s (+0.6–0.9 s; GPU cache เย็น ≈ +10 s) | **1.19–1.29 s (+0)** |
| 8 | Chrome โหมดสดพร้อมทุก workload (12 utt.) | ข้อความ 4.33/6.26 · เสียง 4.97/7.57 s | 4.49/5.58 · 4.68/6.19 s |

หมายเหตุ: ข้อ 8 วัดจาก `[lat]` ของหน้าเว็บ (handsDown → result / audioStart) บนคลิป TSL51 ประโยคยาว 3 ประโยค วน 4 รอบ — n เล็ก ใช้ดูว่าไม่ถดถอย ไม่ใช่ตัวเลขหลัก · ข้อ 5 ผันผวนมาก (shader compile ของ GPU) ทั้งเดิมและใหม่

**เทียบเป้าหมาย Phase 5 ใน prompt:** TTS checkpoint ≤ 5 s ✅ (0.25 s อ่าน, ~1 s load) · TTS startup ≤ 20 s ✅ บางส่วน (19.2–21.0 s; 29.3 s รอบแรกหลังเครื่องว่าง) · Sign API ≤ 10–12 s ✅ (6.8–10.3 s) · Browser known profile ≤ 2 s ✅ (1.2–1.4 s) · Failed GPU trial 0 s เมื่อมี profile ✅ · Face first ≤ 0.7 s ✅ (521–668 ms) · TTS warm คงคุณภาพ ✅ (ไม่เร็วขึ้น) · Sign compute ผลเหมือนเดิม ✅

## 6. Deployment + rollback

```powershell
docker compose up -d --build        # ครั้งแรก: volume model-cache เติมเอง (~10 s ต่อโมเดล, SHA-256 ตรวจทุกไฟล์)
```
| ต้องการ | ทำ |
|---|---|
| ปิด model cache ทั้งหมด (กลับไปอ่าน bind mount) | `MODEL_CACHE= docker compose up -d` |
| ล้าง / สร้าง cache ใหม่ | `docker compose down` แล้ว `docker volume rm thaislm_model-cache` |
| f5 import แบบเต็ม / สร้างโมเดลแบบเดิม | `F5_LEAN=0` / `F5_FAST_INIT=0` (ใส่ใน environment ของ tts) |
| ไม่ใช้ cache ของ encoder rewrite | `THAISLM_ENC_CACHE=0` |
| MMS โหลดตอน start | `SPEECH_MMS_DELAY_S=0` · ไม่ preload: `SPEECH_MMS_PRELOAD=0` |
| ขนาดการรอช่วง start | `SPEECH_READY_WAIT_S`, `SPEECH_READY_QUEUE` |
| browser ลอง set-up ใหม่ | `?mpreset=1` หรือ `thaislmResetHardware()` |
| ทั้งรอบ | `git revert` commit นี้ แล้ว `docker compose up -d --build` |

Deploy ที่ environment ใหม่ (server Linux / Mac / cloud VM): ไม่มีขั้นตอนเพิ่ม — volume ถูกสร้างและเติมเอง, ทุก fallback คือพฤติกรรมเดิม. Disk ที่ใช้เพิ่ม: สำเนาโมเดล ~1.4 GB (+ version ก่อนหน้า 1 ชุดเมื่อเปลี่ยนโมเดล) บน volume ของ Docker.

**ตรวจความพร้อม Docker ครั้งสุดท้าย** (`docker compose config -q` ผ่าน · `docker compose up -d` ครบ 6 service รวม reverse-api / reverse-speech): ทุก service **healthy ภายใน 45 s** — TTS ช้ากว่าตาราง (loading 26.7 s, warming 11.4 s) เพราะ reverse-speech โหลด Whisper/NLLB พร้อมกันบน CPU/GPU เดียวกัน (ตัวเลขในตารางด้านบนวัดเฉพาะ 4 service ของฝั่ง forward) · `/tts/health/ready`, `/api/health/ready`, `/sign/live`, `/t2s/health` ตอบ 200

## 7. ข้อจำกัด / สิ่งที่ยังไม่ปิด

- ไม่ได้ reboot เครื่องเพื่อวัด "หลังเปิดเครื่อง" จริง — TTS ยังมี import torch/f5 + CUDA init ~10 s ที่ขึ้นกับ disk cache ของ VM
- TTS warm (NFE 12) ไม่เร็วขึ้นในรอบนี้ — sampler/NFE ไม่แตะตามกฎ; ก้าวถัดไปที่เป็นไปได้: fix seed ให้ plain v4 (ทำให้ warm-up ลดได้และเสียง reproducible — เปลี่ยนพฤติกรรม ต้องฟังก่อน), distillation / consistency (ต้อง train)
- Emotion mix ยังปิด (ไม่มีคลิป THAI-SER ในเครื่องนี้) — ถ้าใส่คลิปแล้ว path warm-up ผ่าน mix + reference cache จะทำงาน (โค้ดพร้อม แต่ยังไม่ได้วัดบนเครื่องนี้)
- Chrome เปิดครั้งแรกสุด (profile ใหม่) ยังต้องลอง GPU เต็ม 1 ครั้ง (~10 s บน GPU cache เย็น) — ตั้งใจ: เครื่องที่ GPU เต็มใช้ได้จะเร็วที่สุด
- ระหว่างวัด benchmark รอบแรก ๆ request ของ script ถูก sign-api บันทึกลง `cache/live_requests` (160 ไฟล์ของวันนี้) — **ลบออกแล้วทั้งหมด** (ทุกไฟล์ที่สร้างหลังเริ่มงาน), รอบหลังรันด้วย `THAISLM_SAVE_REQUESTS=`

## 8. ไฟล์ที่เปลี่ยน / เครื่องมือ

| ไฟล์ | การเปลี่ยนแปลง |
|---|---|
| `modules/model_sync.py` (ใหม่) | verified model cache บน volume |
| `modules/runtime.py` | cache ของ GCN MatMul rewrite (`_derived_path`) |
| `models/Speech-model-v4-TTS/tts.py` | lean f5 import, local Vocos, no-init construction |
| `webapp/tts/app.py`, `webapp/tts/Dockerfile` | lifecycle: live/ready, bounded wait, MMS หลัง ready, ref cache |
| `webapp/api/app.py` | model/face จาก cache, `/health/live` `/health/ready` |
| `docker-compose.yml` | volume `model-cache`, `MODEL_CACHE` |
| `webapp/web/lib/mpProfile.ts` (ใหม่), `lib/detector.ts`, `lib/holistic.ts` | hardware profile ถาวร |
| `scripts/latency_opt/startup_bench.py` (ใหม่) | cold start + first requests N รอบ (`compose down → up`) |
| ผลดิบ | `cache/latency_opt/startup_{old,new}.json`, `e2e_opt2_{old,new}.json`, `sign_golden_opt2base.json`, `sign_golden_docker_old.json` |

```powershell
python scripts/latency_opt/startup_bench.py cache/latency_opt/startup_new.json --rounds 3
```
(ตั้ง `$env:THAISLM_SAVE_REQUESTS=""` ก่อนรัน benchmark ทุกตัว เพื่อไม่ให้ request ทดสอบถูกบันทึกลง `cache/live_requests`)

Research references: `research-paper/related-work.txt` หมวด **X** (X1–X6 + OUR IDEA X-a, X-b)
