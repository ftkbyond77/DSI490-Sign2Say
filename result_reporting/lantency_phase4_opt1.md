# ThaiSLM — Phase 4 · Latency Optimization (opt1)

วันที่ 29 พ.ย. 2026 · branch `main` (ฐาน `265615d`) · prompt: `prompt/phase4/latency_opt1.md`
เครื่องวัด: Windows 11, AMD Ryzen 5 7535HS (6C/12T), RTX 2050 4 GB, Docker Desktop (VM 12 CPU / 7.9 GB) · ค่าใช้จ่าย cloud: **$0** (ไม่ใช้ GCP / Modal)

## 0. สรุปหนึ่งหน้า

**กฎเหล็ก:** latency ต้องลด โดยที่ Sign Recognition ต้องไม่เปลี่ยน → ทุกการเปลี่ยนแปลงฝั่ง sign ในรอบนี้เป็น **การคำนวณแบบเดิมทุกตัวเลข** (ไม่แตะ weight, feature, normalization, window, FPS, segmentation, threshold, decoder) และพิสูจน์ด้วย golden check

| ส่วน | ก่อน (main เดิม) | หลัง (phase 4) | ผลต่อความถูกต้อง |
|---|---|---|---|
| Sign server compute (in-process, docker image, 72 utterance, p50 / p90) | 1,087 / 2,062 ms | **504 / 1,022 ms** | **0 ความต่าง** ใน 72/72 (คำ, สถานะ, p 6 ตำแหน่ง, เวลา, top-3, embedding, ประโยค, อารมณ์) |
| Encoder pass ใน container (T = 140) | 699 ms | **259 ms** | bit-identical (max \|diff\| = 0.0) |
| Face-picture branch ใน /translate (45 crop) | 4,949 ms | **267 ms** | ผลเหมือนกันทุก field |
| TTS ประโยคใหม่ (model, warm, p50) | 1.68 / 1.51 s | **0.69 / 0.72 s** | Whisper-CER 0.024/0.030 → **0.011/0.028** (2 seed) |
| ทั้ง stack ผ่าน gateway (แบบเว็บ: มี face crops) — /translate p50 / p90 | 2.85 / 5.96 s | **0.80 / 2.13 s** | ผล sign เหมือนกัน 71/71 |
| ข้อความขึ้นจอหลังลดมือ (live, p50) | 3.65 s | **1.60 s** (ขอบล่างคือกติกาจบประโยค 1.5 s) | — |
| เสียงเริ่มพูด (ประโยคใหม่, ไม่มี crop / มี crop) | 3.42 / 5.12 s | **2.42 / 3.09 s** | ข้อความที่พูดเหมือนกัน 71/71 |
| Chrome จริง + กล้องปลอม (p50, n เล็ก) | ข้อความ 4.01 s · เสียง 4.11 s | ข้อความ **2.07–2.24 s** · เสียง **≈3.5 s** | — |

**ตอบเป้า 1–2 วินาที:** *ข้อความ* ทำได้แล้ว (p50 ≈ 1.5–1.6 s หลังลดมือ ตอนนี้ช้าแค่ตามกติกา "จบประโยค" 1.5 s ของเว็บ ไม่ใช่เพราะ compute) · *เสียง* ลดลง ~1–2 s แต่ยัง ≈ 2.4–3.5 s (ส่วนที่เหลือ: รอ tail 0.8 s ตามกติกา v12 + sign ~0.6 s + TTS ~0.65 s) — ดูข้อ 8 สำหรับก้าวต่อไป

**ข้อค้นพบใหม่ที่สำคัญ 3 ข้อ**
1. **"Docker encoder ช้ากว่า host 2 เท่า" (ค้างมาตั้งแต่ phase 3) = Einsum** — ONNX Runtime บน Linux CPU รัน ST-GCN Einsum `nkctv,kvw->nctw` ช้ามาก (57 % ของ encoder) → เขียนกราฟใหม่ใน memory เป็น Transpose·Reshape·MatMul (สมการเดียวกัน) → เร็วขึ้น 2.7× และ **bit-identical**
2. **คอขวดจริงบนเว็บคือ face-picture branch** ไม่ใช่ sign: เว็บส่ง face crop ทุกใบ 2 รอบ (/v1/face ตอนทำท่า + /v1/translate ตอนจบ) และ EfficientNet-B2 260 px ใช้ ~75 ms/ใบ → 0.7–3 s ต่อ request (รายงาน metrics-ov1 ไม่เห็น เพราะ replay ไม่มี crop)
3. **EPSS + Sway ใช้ร่วมกันได้บน ThonburianTTS ภาษาไทย** — EPSS-7 อย่างเดียว CER ขึ้นเล็กน้อย (+0.015) แต่ใส่ Sway −1 แล้วไม่แย่ลง (กลับดีกว่า baseline ในรอบแรก) ที่ 2.3× เร็วขึ้น

## 1. Bottleneck analysis (ก่อนแก้)

**Timeline ของโหมดสด** (web/lib/useSignEngine.ts, กติกา v12 — ไม่แตะ): ลดมือ → รอ tail 0.8 s (request ต้องมีเฟรมถึง lastUp + 0.8 s) → ส่ง early request → [sign + face] → ข้อความแสดงเมื่อ max(จบประโยค 1.5 s, ผลกลับ) → prefetch เสียง → [TTS] → เล่นเสียง

| ส่วน (ก่อนแก้) | เวลา | หมายเหตุ |
|---|---|---|
| "Tagger" 748 ms ในรายงานเดิม | encoder 696 ms + BiGRU 8 ms + gate 8 ms | **BiGRU ไม่ใช่คอขวด** — ตัวที่ช้าคือ Uni-Sign encoder (ST-GCN + mT5, 92 M param, FP32) ที่รันทั้ง utterance |
| encoder op profile (container, T = 140) | Einsum 292 ms (57 %), Conv 84, MatMul 81 | Windows build: Einsum 66 ms → ปัญหาเฉพาะ Linux kernel |
| "Spotting" 682 ms | span head 86, lmenc 30, numpy bank scoring / decoder ~150 ms | Python/NumPy กระจายหลายจุด |
| parse request (2 MB JSON, 10 s) | json.loads 50 + validate 17–65 + model_dump 15–90 ms | |
| บันทึก request เพื่อ diagnosis | dump + gzip ระดับ 9 ทำ **ก่อน** ตอบ | default ใน compose เปิดอยู่ |
| face-picture branch ใน /translate | 0.7–2.9 s (บนเว็บจริง) | ทำ **หลัง** sign และซ้ำกับ /v1/face |
| TTS (F5, EPSS-16, fp16, SDPA) | 1.5–1.7 s; ODE ≈ 97–118 ms/step, Vocos 6–11 ms | ใช้ EPSS อยู่แล้ว (f5_tts 1.1.22 `use_epss=True` default) |
| GPU idle | ประโยคใหม่ 0.71 → 0.86 s หลังว่าง 8 s | clock ของ GPU laptop ลด |

## 2. Experiment matrix (แยกหมวด เปลี่ยนทีละตัว)

| หมวด | TTS | Sign / Face | ผล |
|---|---|---|---|
| **A. System** | GPU pre-warm (`/tts/v1/warm`) | request parse แบบ JSON-mode, บันทึก request แบบ background, face nets รันขนานกับ sign, **face crop cache**, face warm-up batch 16 | ใช้ทั้งหมด |
| **B. Runtime** | fp16 + SDPA (มีอยู่แล้ว), torch.compile / CUDA graphs (ประเมิน ไม่ใช้) | **Einsum → MatMul rewrite**, ORT threads 4/6/8/12 (ผลเหมือนกัน, คง 8), face session spin-off | rewrite + spin-off ใช้ |
| **C. Inference algorithm** | **EPSS 16/12/10/7/6/5**, **Sway −1**, guidance interval (cfg_until 0.5) | Dynamic INT8 (ปฏิเสธไว้แล้วตั้งแต่ v10: top-1 0.957), BiGRU INT8 (ไม่มีอะไรให้ได้: 8 ms) | EPSS-7 + Sway ใช้; guidance cut = opt-in |
| **D. Model research** | consistency distillation / FlashSpeech / DMOSpeech / Matcha-TTS | distillation encoder | ประเมินเท่านั้น (ต้อง retrain) |

## 3. Sign Recognition — computational only (Priority 2 ตามกฎเหล็ก)

### 3.1 Exact encoder graph rewrite (`modules/runtime.gcn_matmul`)
ทุก Einsum `nkctv,kvw->nctw` (A = adjacency คงที่ [k,v,w]) → `Transpose(x → n,c,t,k,v) · Reshape(n,c,t,k·v) · MatMul(A.reshape(k·v, w))` — ผลรวมเดียวกัน · ทำใน memory ตอนโหลด (ไม่มีไฟล์โมเดลใหม่, ใช้ได้กับ model-v10/v12 ทุกโฟลเดอร์) · ต้องมี package `onnx` (เพิ่มใน `webapp/api/requirements.txt`)

| T (เฟรม) | max \|diff\| | container: Einsum → MatMul (8 threads) |
|---|---|---|
| 30–400, batch 1 และ 4 (มี padding) | **0.0** ทุกกรณี | T = 140: 699 → 259 ms (12 threads: 585 → 207 ms) |

### 3.2 อื่น ๆ (ไม่เปลี่ยนตัวเลข)
* **ORT threads:** 4/6/8/12 ให้ผล bit-identical; 12 ไม่เร็วกว่า 8 ใน end-to-end (encoder 224 vs 219 ms) → **คง 8** (เหลือ core ให้ MediaPipe ในเบราว์เซอร์)
* **Request parse:** `TranslateRequest.model_validate_json` (Rust) + ใช้ field ที่ validate แล้วโดยตรง (ไม่ `model_dump`) — ค่า float เดียวกัน, error 422 เหมือนเดิม
* **บันทึก request:** ย้ายไป thread แยก — ไฟล์และเนื้อหาเหมือนเดิม

### 3.3 Quality regression (กฎเหล็ก)
* `scripts/latency_opt/sign_bench.py check` (in-process, production pipeline, 72 utterance จากกล้องจริง): **0 ความต่าง** — ทั้งด้วยโค้ดใหม่ และด้วย rollback `THAISLM_ENC_MM=0`
* ทั้ง stack ผ่าน gateway (LLM layer เปิด, 71 utterance): ผล sign/ประโยค **0 ความต่าง**, ข้อความที่พูด 71/71 เหมือนกัน
* ข้อสังเกตตรงไปตรงมา: ตั้ง `ORT_THREADS=8` แบบ explicit ครั้งหนึ่ง p ของ 1 segment ต่างที่ทศนิยมตำแหน่งที่ 6 (0.820399 vs 0.820400 — float rounding) คำ / สถานะ / candidate / ประโยคเหมือนเดิม และ API ปัดเป็น 3 ตำแหน่ง
* **ไม่ได้ทำ (ตั้งใจ):** ลด FPS, ลด window, ลด threshold, เปลี่ยน normalization / segmentation, INT8 encoder, sign บน GPU (แย่ง GPU กับเบราว์เซอร์ + ตัวเลขเปลี่ยน)

## 4. Face-picture branch (คอขวดใหม่ที่เจอจากการทดสอบในเบราว์เซอร์จริง)
1. **Exact crop cache** (`modules/face_fer._Member.logits`): ผลต่อ crop ของทั้ง 2 net ไม่ขึ้นกับ crop อื่นใน batch (วัด bit-identical ที่ batch 1 / 5 / 21) → crop ที่ /v1/face คำนวณไปแล้วตอนทำท่า ไม่ต้องรันซ้ำใน /translate · key = pixel ของ crop, LRU 1,024 ใบ (`FACE_CACHE=0` ปิด)
2. **รันขนานกับ sign:** `FaceBranch.prepare` (net ทุก crop) เริ่มบน face thread ก่อน sign pipeline, `finish` (summary ต่อ segment) หลัง sign — ฟังก์ชันเดิม input เดิม; deadline เดิม (3 s) นับหลัง sign เสร็จ
3. **Warm-up batch 16 crop** ตอน start: batch ใหญ่ครั้งแรกช้ากว่า ~3× (202 vs 75 ms/ใบ) ทำให้ /v1/face แรก ๆ timeout แล้วงานค้างคิว
4. ปิด spin-wait ของ face session (รันข้าง sign แล้ว)

`scripts/latency_opt/face_cache_check.py`: 45 crop (40 ผ่าน live แล้ว) → **identical = true**, face ใน /translate 4,949 → 267 ms

## 5. TTS (Priority 1) — ThonburianTTS v4 (F5-TTS + Vocos)

### 5.1 Paper review + applicability
| วิธี | ประเภท | ใช้กับ checkpoint เดิม | ผลบนเครื่องเรา |
|---|---|---|---|
| **EPSS** (Fast F5-TTS, Interspeech 2025) | drop-in inference | ได้ (f5_tts 1.1.22 มี grid 5/6/7/10/12/16; production ใช้ EPSS-16 อยู่แล้ว) | 16 → 7 steps: 2.4× |
| **Sway Sampling** (F5-TTS) | drop-in inference | ได้ | ร่วมกับ EPSS-7: CER ไม่แย่ลง |
| Guidance interval (Kynkäänniemi 2024) | drop-in inference (ดัดแปลงเป็นตัวเร่ง) | ได้ | −17 % เวลา CER เท่าเดิม; **ไม่เปิด default** เพราะ CFG ขยายผลของ emotion tag (ยังไม่ได้ฟังยืนยัน) |
| fp16 / SDPA | runtime | มีอยู่แล้ว | — |
| torch.compile / CUDA graphs | runtime | ต้อง Triton (ไม่มีบน Windows host), sequence length เปลี่ยนทุกประโยค → recompile | ODE step เป็น compute-bound (~97 ms/step, 337 M param, ~520 token) → ได้ไม่กี่ % ไม่คุ้มความเสี่ยง |
| Vocos optimization | runtime | — | Vocos 6–11 ms (< 1.5 %) → ไม่ต้องทำ |
| Reference สั้นลง | system | ได้ แต่เปลี่ยนเสียง | มี clip สั้นของผู้พูดเดียวกันแค่ 2 (ชาย) / 0 (หญิง) → เก็บไว้เป็นงานต่อ |
| FlashSpeech / LCM / DMOSpeech | ต้อง retrain (distillation) | ไม่ | งานวิจัยระยะยาว (budget $2–3 ไม่พอทำอย่างปลอดภัย) |
| Matcha-TTS | สถาปัตยกรรมใหม่ | ไม่ | ไม่ทำ |

### 5.2 Benchmark (RTX 2050, warm, model only, voice male + female, seed เดียวกันต่อ clip, ASR = Whisper-th-medium ในเครื่อง)
Δ CER = paired vs baseline (95 % bootstrap CI)

| config (round 1, seed 1234, 40 clip) | เวลา p50 | ODE / Vocos | CER | Δ CER [CI] | คำท้ายครบ |
|---|---|---|---|---|---|
| **base (EPSS-16, sway 0) — เดิม** | 1,680 ms | 1,670 / 9 | 0.024 | — | 0.93 |
| EPSS-12 | 1,184 | 1,172 / 8 | 0.062 | +0.038 [+0.004, +0.076] | 0.90 |
| EPSS-10 | 970 | 960 / 9 | 0.054 | +0.030 [+0.001, +0.062] | 0.90 |
| EPSS-7 | 691 | 680 / 9 | 0.039 | +0.015 [−0.012, +0.044] | 0.95 |
| EPSS-6 | 590 | 582 / 8 | 0.038 | +0.014 [−0.017, +0.046] | 0.97 |
| **EPSS-7 + Sway −1 — ใหม่** | **693** | 681 / 8 | **0.011** | **−0.012 [−0.029, 0.000]** | 0.93 |
| EPSS-7 + cfg cut 0.5 | 652 | 643 / 8 | 0.033 | +0.009 [−0.022, +0.039] | 0.97 |

| round 2 (seed 777, 40 clip) | เวลา p50 | CER | Δ CER [CI] |
|---|---|---|---|
| base | 1,507 | 0.030 | — |
| **EPSS-7 + Sway** | **722** | 0.028 | −0.001 [−0.028, +0.023] |
| EPSS-6 + Sway | 533 | 0.034 | +0.004 [−0.020, +0.031] |
| EPSS-5 + Sway | 450 | 0.038 | +0.008 [−0.020, +0.038] |
| EPSS-7 + Sway + cfg cut 0.5 | 598 | 0.028 | −0.001 [−0.028, +0.023] |

**อารมณ์:** happy 40 clip: EPSS-7+Sway CER 0.085 vs 0.020 — มาจาก **clip เดียว** ("อยากกินข้าว", 0.97 s) ที่ Whisper แต่งคำต่อท้ายที่ไม่มีในเสียง (0.97 s ใส่คำได้ไม่พอ; รูปพลังงานเหมือน baseline) · stress test happy/sad × 2 seed × 12 วลีสั้น × 2 เสียง (96 clip): Δ CER −0.003, −0.003, −0.002, +0.001 (CI คร่อม 0 ทุกชุด) · VRAM เท่าเดิม 752 MB

**เลือก:** EPSS-7 + Sway −1 (`config.json` default_nfe 7, default_sway −1) — เร็ว 2.2–2.4× คุณภาพเทียบเท่า · ยังไม่มี human listening test (ข้อจำกัด)

### 5.3 System-level ของ TTS
* **GPU pre-warm:** เว็บยิง `POST /tts/v1/warm` ตอนส่ง early request (~0.6 s ก่อนรู้ข้อความ) → transformer pass บน zeros 1 ครั้ง (ไม่ใช้ random, ไม่ยุ่ง cache, ข้ามถ้ามีงานจริง) · หลังว่าง 8 s: ประโยคใหม่ 0.86 → **0.62 s**
* **ทุก device (auto-detect):** NVIDIA GPU → v4 EPSS-7+Sway (~0.65 s) · ไม่มี GPU / Mac → MMS-TTS VITS บน CPU (~0.5 s) — v4 บน CPU แม้ 7 steps ยัง 14 s (เดิม 32 s) จึงไม่ใช่ default · sign = ONNX CPU ทุก device

## 6. End-to-end (stack จริงใน docker ผ่าน gateway :8080)
`scripts/latency_opt/e2e_bench.py` — เรียกตามลำดับเดียวกับเว็บ (translate/stream → shownText ที่ P ≥ 0.8 → /tts/v1/speak ด้วยอารมณ์ที่ server เลือก) บน 71 utterance ที่บันทึกจากกล้องจริง; old = image + โมเดลจาก HEAD เดิม, new = phase 4

| สถานการณ์ | ตัวชี้วัด (p50 / p90) | old | new |
|---|---|---|---|
| ไม่มี face crop | /translate | 0.89 / 2.05 s | **0.66 / 1.50 s** |
| | ข้อความขึ้นจอ | 1.69 / 2.85 s | **1.50 / 2.30 s** |
| | เสียง (ประโยคใหม่) | 3.42 / 5.91 s | **2.42 / 4.37 s** |
| มี face crop แบบเว็บ | /translate | 2.85 / 5.96 s | **0.80 / 2.13 s** |
| | ข้อความขึ้นจอ | 3.65 / 6.76 s | **1.60 / 2.93 s** |
| | เสียง (ประโยคใหม่) | 5.12 / 7.68 s | **3.09 / 5.62 s** |
| ว่าง 8 s ก่อนแต่ละ utterance | เสียง (ประโยคใหม่) | — | 2.72 s → **2.48 s** (pre-warm) |

**Chrome จริง** (หน้าต่างมองเห็น, กล้องปลอมเล่นคลิปประโยคจริง 3 คลิป, เวลาจาก `[lat]` ของหน้าเว็บ, นับจากลดมือ): old ข้อความ p50 4.01 s / เสียง 4.11 s · new ข้อความ 2.07 / 2.24 s (2 รอบ) / เสียง steady ≈ 3.5 s · มีรอบหนึ่ง (new2) ช้ากว่า (3.6 s) ขณะเครื่องมีงานอื่น (notebook ที่รันอยู่) — ตัวอย่างน้อยและแกว่ง ใช้เป็นการยืนยันทิศทาง ไม่ใช่ตัวเลขหลัก

## 7. Deployment configuration + rollback
| ตัวแปร | ค่าใหม่ (default) | rollback |
|---|---|---|
| `THAISLM_ENC_MM` | 1 (rewrite Einsum → MatMul) | `THAISLM_ENC_MM=0` |
| `FACE_CACHE` | 1024 crop | `FACE_CACHE=0` |
| `SPEECH_NFE` / `SPEECH_SWAY` | 0 / "" (= config.json: 7 / −1) | `SPEECH_NFE=16 SPEECH_SWAY=0 docker compose up` |
| `SPEECH_CFG_UNTIL` | "" (guidance ทุก step) | ทดลอง `0.5` (เร็วขึ้น ~17 %) |
| `ORT_THREADS` | auto = min(8, cpu) (เดิม) | — |

`docker compose up --build` พร้อมใช้ (ทดสอบ build + up + health ครบทุก service: gateway, web, sign-api, tts) · ต้อง rebuild image ของ sign-api (มี `onnx`), tts และ web
ข้อควรรู้: ภายใน ~10 s หลัง *สร้าง container ใหม่* request แรกอาจค้าง (nginx `resolver valid=10s` ยังจำ IP เก่า) — เป็นทั้ง old และ new, ไม่เกิดหลัง `restart` หรือในการใช้งานปกติ

## 8. สิ่งที่ยังไม่ถึงเป้า + ก้าวต่อไป
* เสียง ≈ 2.4–3.5 s: ประกอบด้วย tail 0.8 s (กติกา v12, เปลี่ยนแล้ว WER เปลี่ยน — ไม่แตะ) + sign ~0.6 s + TTS ~0.65 s
  1. **Consistency distillation ของ ThonburianTTS-v4** (แนว DMOSpeech/FlashSpeech, 2–4 step): TTS 0.65 → ~0.2 s — ต้อง train (Modal), ต้องฟังยืนยันภาษาไทย/อารมณ์ใหม่
  2. **ส่งเฟรมล่วงหน้าผ่าน WebSocket ที่เปิดอยู่แล้ว** แทนการ upload 2 MB ตอนจบ (~50–100 ms) — ต้องพิสูจน์ว่าเฟรมตรงกันทุกตัว
  3. **Reference สั้นลง** (ลด sequence ~30 %) เมื่อมี clip สั้นของผู้พูดเดียวกันที่ฟังผ่าน
  4. เปิด guidance cut (−17 %) หลังมีการฟังยืนยันอารมณ์
  5. Human listening test ของ EPSS-7 + Sway (ยังไม่มี)

## 9. Software / hardware
ONNX Runtime 1.23.2 (CPU EP), onnx 1.17.0, NumPy 1.26.4 (sign-api, python:3.11-slim) · torch 2.7.0 + CUDA 12.8 (tts image; host torch 2.11), f5-tts 1.1.22, Vocos charactr/vocos-mel-24khz · Whisper-th-medium (CTranslate2, จาก image reverse-speech) สำหรับ CER · Chrome 158 (CDP)

## 10. ไฟล์ที่เปลี่ยน / เครื่องมือ
* `modules/runtime.py` — gcn_matmul + _fast_model (encoder rewrite)
* `modules/face_fer.py` — prepare / finish, exact crop cache, spin-off
* `webapp/api/app.py` — JSON-mode parse, background save, face ขนาน sign, face warm-up batch 16 · `webapp/api/requirements.txt` — onnx
* `models/Speech-model-v4-TTS/tts.py` — sampler (EPSS on/off, Sway, cfg_until; path เดิมเรียก f5_tts ตรง ๆ = bit-identical) · `config.json` — 7 / −1
* `webapp/tts/app.py` — `/v1/warm`, SPEECH_SWAY / SPEECH_CFG_UNTIL · `webapp/web/lib/api.ts`, `lib/useSignEngine.ts` — warmVoice ตอน early request
* `docker-compose.yml` — env ของ sampler (rollback ตัวแปรเดียว)
* `scripts/latency_opt/`: `sign_bench.py` (golden + profile), `encoder_matmul.py` (parity), `face_cache_check.py`, `tts_bench.py`, `tts_quality.py` (Whisper CER), `e2e_bench.py` (stack A/B)
* `research-paper/related-work.txt` — section W (W1–W11 + OUR IDEA W-a…W-c)

## 11. Extractor fix — มือไม่ถูกจับ (โดยเฉพาะชูสองมือแล้วจับได้ข้างเดียว)

**ไม่ได้เกิดจาก phase 4** (ไม่ได้แตะ extractor และ Python MediaPipe Holistic รุ่นเดียวกันก็พลาดแบบเดียวกัน) — เป็นข้อจำกัดเดิมของ Holistic: หามือผ่านกรอบที่คำนวณจาก pose (ข้อมือ / ข้อศอก) เมื่อแขนท่อนล่างหลุดขอบล่างของภาพ ยกมือข้างหน้า ชิดหน้า กำมือที่ใบหน้า หรือประกบมือ กรอบจึงพลาดมือ (recovery แบบ lab4 ก็อิงข้อมือของ pose จึงช่วยไม่ได้)

**วิธีแก้:** เติมมือที่ Holistic ไม่คืนมาด้วย **Hand Landmarker แบบเต็มภาพ** (palm detector ของตัวเอง, VIDEO tracking) เฉพาะเฟรมที่ขาดมือ · รับเฉพาะมือที่ (1) ไม่ใช่มือเดียวกับที่ Holistic มีแล้ว (เทียบทั้ง 21 จุด — มือประกบข้อมือชิดกัน) (2) ข้อมืออยู่ใกล้ข้อมือ pose ของข้างนั้น ≤ 1 ช่วงไหล่ (3) ใกล้ข้างนั้นกว่าอีกข้าง (ยกเว้นอีกข้าง Holistic มีแล้ว) · **ฝั่ง server ตัดมือที่เติมทิ้งถ้าอยู่ในช่องว่างสั้น ≤ 0.5 s ที่มีมือจริงขนาบ** (ช่องว่างแบบนี้ระบบ interpolate อยู่แล้ว) → ตรงไหนที่ Holistic เคยจับได้ input เหมือนเดิม
ไฟล์: `modules/hand_recovery.py` (HandFill, assign_fill, keep_fill) · `modules/mediapipe_pose.py` · `modules/pipeline.py` (prune_filled_hands) · `webapp/web/public/workers/holistic.worker.js` (fillHands, GPU ~10 ms/เฟรม) · `webapp/api/app.py` (`fl` ต่อเฟรม; live stream ใช้มือ Holistic อย่างเดียวเหมือนเดิม) · `webapp/web/Dockerfile` (**เดิมไม่มี hand_landmarker.task ใน image เลย → 404**) · ปิด: `localStorage thaislm.hand.fill = "0"` / `THAISLM_HAND_FILL=0`

| วัดบน | ตัวชี้วัด | ก่อน | หลัง |
|---|---|---|---|
| คลิปกล้องจริงของผู้ใช้ (63 s, label จำนวนมือที่เห็นทีละวินาที, Python) | hand recall | 0.797 | **0.886** |
| | เห็น 2 มือ → จับครบ 2 | 0.54 | **0.73** (ชูสองมือแบ/กำ: 0.87–1.00) |
| | เห็น 1 มือ → จับได้ | 0.87 | **0.93** |
| | ไม่มีมือ → มือปลอม | 0.03 | 0.03 |
| Chrome จริง (คลิปเดียวกันเป็นกล้อง, บันทึกเอง, 2 รอบ/ฝั่ง) | both / any / fps | 0.19–0.22 / 0.92 / 13.3 | **0.28–0.32 / 0.96–0.97** / 11.5 |
| Chrome จริง โหมดสด (3 utterance/ฝั่ง) | both / any / fps | 0.25–0.30 / 0.91–0.94 / 9.4–9.9 | **0.35–0.37 / 0.95–0.98** / 8.3–9.0 |
| Recognition 83 คลิปทดสอบ (64 มี label) | ถูกที่แสดง / top-1 ถูก / ผิดที่แสดง | 53 / 57 / 3 | **53 / 57 / 3** |
| Golden 72 utterance (request ไม่มีมือเติม) | ความต่าง | — | **0** |

* ยังพลาด: **ประกบมือ / มือบนศีรษะ** — แม้ detector เต็มภาพก็เห็นเป็นมือเดียว (ขีดจำกัดของโมเดล)
* ค่าใช้จ่าย: ~1–2 fps บนเว็บ (GPU) — EA-v12 พบว่า fps ไม่ใช่สาเหตุของคำผิด
* การเติมทุกช่องว่าง (ไม่ตัดช่องสั้น) ทำให้ถูกที่แสดงลด 53 → 52 จึงใช้กฎตัดช่องสั้น · เครื่องมือ: `scripts/extractor_eval.py` (recall / sign A/B)

## 12. TTS benchmark: Local (หลัง optimize, NFE 7 / 10 / 12 / 16) เทียบ OpenAI API `gpt-realtime-2.1-mini`

วันที่ 29 พ.ย. 2026 · **benchmark อย่างเดียว ไม่เปลี่ยนโค้ด** (สคริปต์ทดสอบชั่วคราว ลบแล้วหลังวัด) · ค่าเริ่มต้นปัจจุบันของเว็บ = **NFE 12** (ตามที่เจ้าของปรับหลังฟัง NFE 7 แล้วรู้สึก "รวบ" เช่น สวัสดี → สัสดี)

### 12.1 วิธีทดสอบ
* **ประโยค:** 12 ประโยคเดียวกันทุกระบบ (แบบที่ระบบภาษามือพูดจริง + ประโยคยาว; มี **"สวัสดี" 3 ประโยค**) × **2 เสียง** × **4 อารมณ์** (Natural, Happy, Sad, Angry) = 96 clip ต่อระบบ
* **Local:** `models/Speech-model-v4-TTS` (ThonburianTTS-v4 fine-tune, EPSS + Sway −1) บน RTX 2050, warm, seed คงที่ต่อประโยค · เสียงชาย/หญิง = profile `male`/`female` · อารมณ์ = emotion tag + PSOLA (intensity 0.5 = ทางเดียวกับ service) · NFE 7 / 10 / 12 / 16 (+ 12 ที่ speed 0.8 เพื่อดูผลของความเร็วพูด)
* **API:** `gpt-realtime-2.1-mini` (Realtime API, WebSocket, PCM 24 kHz) · **ash = ชาย, shimmer = หญิง** · instructions ละเอียด: อ่านภาษาไทย *ตามตัวอักษรทุกคำ* ห้ามเติม/ตัด/ตอบ/แปล, ออกเสียงทุกพยางค์ชัด (ระบุตัวอย่าง สวัสดี = sa-wat-dii), วรรณยุกต์ภาษากลาง, "…" = เว้นจังหวะ, + สไตล์ต่ออารมณ์ (Natural: สงบเป็นธรรมชาติ · Happy: สดใส อบอุ่น ยิ้ม · Sad: เบา ต่ำ ช้า แต่ชัด · Angry: หนักแน่น เน้นคำ แต่ควบคุมได้และชัด)
* **การประหยัด cost (แทน Batch API):** โมเดลนี้เป็น realtime-only — ทดสอบแล้ว `/v1/chat/completions` และ `/v1/responses` ตอบ 404 จึง **ใช้ Batch API ไม่ได้** (Batch ยังวัด latency ไม่ได้ด้วย) → ทำแบบ "batch ในเซสชัน": 1 WebSocket session ต่อ (เสียง × อารมณ์) ส่งทุกประโยคในเซสชันเดียว, แต่ละคำขอเป็น **out-of-band response (`conversation: "none"`)** เสียงก่อนหน้าจึงไม่สะสมเป็น input token, instructions เหมือนกันทุกครั้ง → **prompt cache โดน 14,592 / 21,752 input tokens (67 %)**, ผลลัพธ์ cache ไว้ไม่เรียกซ้ำ
* **วัด:** ASR ภาษาไทย (Whisper-th-medium ในเครื่อง, $0) → CER, word recall (ทุกคำของประโยคถูกพูดไหม), คำท้าย, "สวัสดี" · ความเร็วพูดจริง (ตัวอักษร/วินาทีของช่วงที่มีเสียงพูด) · prosody ของอารมณ์เทียบ Natural ของเสียง/ประโยคเดียวกัน (F0 semitone, ช่วง F0, ความดัง dB, อัตราพูด) · latency (เสียงแรก / เสียงครบ) · cost

### 12.2 ผลรวม (96 clip ต่อระบบ)

| ระบบ | CER ↓ | ถูกทั้งประโยค ↑ | คำครบ (word recall) | "สวัสดี" ถูก | ความเร็วพูด (ตัว/วิ) | "สวัสดีครับ" มีเสียงพูดจริง | เสียงแรก p50 / p90 | เสียงครบ p50 / p90 | ค่าใช้จ่าย |
|---|---|---|---|---|---|---|---|---|---|
| Local NFE 7 | 0.016 | 96.9 % | 1.000 | 100 % | 16.4 | 0.43 s | 0.62 / 0.84 s | 0.62 / 0.84 s | $0 |
| Local NFE 10 | 0.012 | 96.9 % | 1.000 | 100 % | 16.1 | 0.43 s | 0.86 / 1.15 s | 0.86 / 1.15 s | $0 |
| **Local NFE 12 (ค่าปัจจุบัน)** | **0.006** 🏆 | **97.9 %** 🏆 | **1.000** 🏆 | **100 %** | 16.1 | 0.44 s | 1.03 / 1.36 s | 1.03 / 1.36 s | **$0** |
| Local NFE 16 | 0.016 | 95.8 % | 1.000 | 100 % | 16.4 | 0.45 s | 1.35 / 1.77 s | 1.35 / 1.77 s | $0 |
| Local NFE 12 + speed 0.8 | **0.002** | 96.9 % | 0.999 | 100 % | 15.1 | 0.42 s | 1.06 / 1.45 s | 1.06 / 1.45 s | $0 |
| **API gpt-realtime-2.1-mini** | 0.013 | 94.8 % | 0.992 | 95.8 % (1 พลาด) | **13.0** 🏆 | **0.71 s** 🏆 | **0.77 / 1.02 s** 🏆 | 0.98 / 1.40 s | ≈ **$0.11 / 96 ประโยค** (≈ $0.001 ต่อประโยค) |

ต่อเสียง (CER): Local NFE 12 ชาย 0.000 / หญิง 0.012 · API ash 0.010 / shimmer 0.017

### 12.3 อารมณ์ (prosody เทียบ Natural ของเสียง/ประโยคเดียวกัน)

| ระบบ | Happy: F0 / ความดัง / อัตรา | Sad: F0 / ความดัง / อัตรา | Angry: F0 / ความดัง / อัตรา | CER N / H / S / A |
|---|---|---|---|---|
| Local NFE 7 | +0.94 st / −1.2 dB / ×1.01 | −0.63 st / −2.3 dB / ×0.90 | +0.68 st / −0.8 dB / ×1.01 | 0.000 / 0.025 / 0.025 / 0.012 |
| Local NFE 10 | +0.93 st / −0.9 dB / ×1.01 | −0.64 st / −2.1 dB / ×0.91 | +0.69 st / −0.9 dB / ×1.02 | 0.000 / 0.025 / 0.012 / 0.012 |
| **Local NFE 12** | **+0.90 st** / −1.1 dB / ×1.01 | −0.67 st / **−2.1 dB** / ×0.91 | **+0.64 st** / −1.0 dB / ×1.02 | **0.000 / 0.012 / 0.000 / 0.012** |
| Local NFE 16 | +1.01 st / −1.4 dB / ×1.03 | −0.55 st / −2.2 dB / ×0.91 | +0.76 st / −1.1 dB / ×1.03 | 0.012 / 0.025 / 0.012 / 0.012 |
| **API** | +0.49 st / **+0.5 dB** / **×1.05** | **−1.09 st** / −0.6 dB / ×0.90 | +0.27 st / **+0.6 dB** / ×0.98 | 0.000 / 0.008 / **0.037** / 0.008 |

(st = semitone ของ F0 เฉลี่ย; อารมณ์ที่ "ถูกทิศ": Happy = สูงขึ้น ดังขึ้น เร็วขึ้น · Sad = ต่ำลง เบาลง ช้าลง · Angry = ดังขึ้น เน้นขึ้น)

### 12.4 ไฮไลต์ — อันไหนดีกว่า อย่างไร

| ด้าน | ดีกว่า | เหตุผล (จากตัวเลข) |
|---|---|---|
| **ความถูกต้องของคำ (ASR)** | 🏆 **Local NFE 12** | CER 0.006 ต่ำสุด, ถูกทั้งประโยค 97.9 %, คำครบ 100 %; API 0.013 / 94.8 % และ **พูด "สวัสดีครับ" (Sad) เป็น "สา-หวัด-ดี"** 1 ครั้ง |
| **ความเป็นธรรมชาติของจังหวะพูด** | 🏆 **API** | API พูด 13.0 ตัว/วิ, Local 15–16 ตัว/วิ (เร็วกว่า ~25 %) · "สวัสดีครับ" API มีเสียงพูดจริง 0.71 s, Local 0.42–0.45 s → **ตรงกับที่เจ้าของได้ยินว่า Local "รวบ / สัสดี"** |
| **เวลาจนได้ยินเสียงแรก** | 🏆 **API** (สตรีม) | API เสียงแรก 0.77 s; Local ต้องสร้างทั้งประโยคก่อน = NFE 7 0.62 s (เร็วสุดโดยรวม), NFE 12 1.03 s |
| **เวลาจนเสียงครบ** | 🏆 **Local NFE 7** | 0.62 s < API 0.98 s ≈ Local NFE 10 0.86 s < NFE 12 1.03 s |
| **อารมณ์ Happy / Angry** | 🏆 **API** (ทิศถูกกว่า) | API ดังขึ้น (+0.5 / +0.6 dB) และ Happy เร็วขึ้น ×1.05; Local ขยับ F0 มากกว่า (+0.9 / +0.6 st) แต่ **เบาลง** (−1 dB, ทิศกลับ) เพราะชั้น PSOLA + กันเสียงแตก |
| **อารมณ์ Sad** | 🏆 **API** ในด้าน pitch, Local ในด้านความเบา | API F0 ต่ำลง −1.1 st (ชัดกว่า Local −0.67 st); ทั้งคู่ช้าลง ×0.90 · แต่ API Sad มี CER สูงสุด 0.037 |
| **ต้นทุน / ความเป็นส่วนตัว / ออฟไลน์** | 🏆 **Local** | $0 ต่อประโยค, ไม่ส่งข้อมูลออกนอกเครื่อง, ทำงานไม่ต้องมีอินเทอร์เน็ต; API ≈ $0.001/ประโยค (≈ 1,100 ประโยคต่อ $1), ต้องต่อเน็ต |
| **ความคงที่ของเสียง / การควบคุม** | 🏆 **Local** | เสียง/อารมณ์กำหนดได้แน่นอน (tag + intensity, seed); API มี reasoning tokens และสไตล์ขึ้นกับ prompt |

**NFE (Local):** NFE 12 = คุณภาพดีที่สุดในชุดนี้ (CER 0.006) · NFE 7 เร็วสุด (0.62 s) แต่ CER 0.016 · NFE 10 อยู่กลาง (0.86 s, 0.012) · **NFE 16 ไม่ได้ดีกว่า 12** (CER 0.016, ช้าสุด 1.35 s) → ค่าที่คุ้มที่สุดคือ **12** (ถ้าต้องการเร็วขึ้น ~0.17 s ยอมรับ 10 ได้)

### 12.5 ข้อค้นพบสำคัญ: "รวบ / สวัสดี → สัสดี" ไม่ได้มาจาก NFE
* ทุก NFE ให้ **ความยาวคลิปเท่ากัน** (1.49 s p50) และเสียงพูดจริงของ "สวัสดีครับ" ยาวแทบเท่ากัน (0.43 → 0.45 s จาก NFE 7 → 16) — NFE มากขึ้นทำให้ **รายละเอียด/ความชัดของพยัญชนะ** ดีขึ้น (CER 0.016 → 0.006 ที่ 12) แต่ **ไม่ได้ทำให้พูดช้าลง**
* ลด `speed` เป็น 0.8: คลิปยาวขึ้น (1.87 s) แต่ความเร็วพูดลดแค่ 16.1 → 15.1 ตัว/วิ และ "สวัสดีครับ" ยัง 0.42 s — เวลาที่เพิ่มกลายเป็นช่วงเงียบ → **ความ "รวบ" เป็นนิสัยการพูดของโมเดล fine-tune** (เสียงอ้างอิง/ข้อมูลพูดเร็ว) ไม่ใช่พารามิเตอร์
* Whisper ให้ "สวัสดี" ถูก 100 % ในทุก NFE ของ Local — ASR มี language model ช่วย "ซ่อม" พยางค์ที่สั้น จึง **ตรวจอาการนี้ไม่ได้**; ตัวชี้วัดที่ตรงกับหูคือ **ความเร็วพูด + ความยาวเสียงพูดจริง** (ข้างบน) และการฟังของคน
* แนวทางแก้ (ยังไม่ได้ทำตามที่สั่ง): (1) เสียงอ้างอิงที่พูดช้าลง (F5 เลียนจังหวะจาก reference) (2) time-stretch เฉพาะช่วงพูดด้วย PSOLA ×1.2 หลังสร้าง (ชั้นเดียวกับอารมณ์, ~25 ms) (3) ระยะยาว: fine-tune ด้วยข้อมูลจังหวะช้า

### 12.6 สรุป
* **ถ้าวัดที่ "คำถูกครบ" → Local NFE 12 ชนะ API** (CER 0.006 vs 0.013, ไม่มีคำผิด/เพี้ยน, $0, ออฟไลน์) และ NFE 12 คือค่าที่ดีที่สุดในกลุ่ม NFE (16 ไม่ได้ดีขึ้น)
* **ถ้าวัดที่ "ฟังเป็นธรรมชาติ / ไม่รวบ / อารมณ์ถูกทิศ / ได้ยินเร็ว" → API ดีกว่า** (พูดช้ากว่า 25 %, "สวัสดี" มีเวลา 0.71 s vs 0.44 s, Happy/Angry ดังขึ้นตามธรรมชาติ, เสียงแรก 0.77 s)
* **ค่าใช้จ่าย API ต่ำมาก** (≈ $0.001/ประโยค แม้ Batch API ใช้ไม่ได้; prompt cache 67 %) แต่ต้องต่อเน็ตและส่งข้อความออกนอกเครื่อง
* **คำแนะนำ:** คง Local NFE 12 เป็นค่าเริ่มต้น (ถูกต้องที่สุด, ฟรี, ทำงานทุกเครื่องที่มี GPU) แล้วแก้ปัญหา "รวบ" ที่ต้นเหตุ = ความเร็วพูด (12.5) — ไม่ใช่เพิ่ม NFE; API เหมาะเป็นตัวเลือกเสริม (โหมด "เสียงธรรมชาติ" เมื่อมีเน็ต) หรือเป็น reference สำหรับ tune จังหวะพูด
* **ข้อจำกัด:** ยังไม่มีการฟังโดยคน (MOS) — ตัวเลขอารมณ์เป็น prosody ไม่ใช่การรับรู้อารมณ์; ASR ภาษาไทยตรวจพยางค์ที่หดไม่ได้; เสียงคนละคน (ash/shimmer vs reference ของเรา); 12 ประโยค × 2 เสียง × 4 อารมณ์ = ช่วงความเชื่อมั่นกว้าง; latency ของ API ขึ้นกับเครือข่าย (วัดจากไทย)

Sources (ราคา): [GPT-Realtime-2.1 mini model page](https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini) · [OpenAI pricing](https://developers.openai.com/api/docs/pricing)
