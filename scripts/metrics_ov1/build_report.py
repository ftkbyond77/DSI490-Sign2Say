"""metrics-ov1 · assemble result_reporting/metrics-ov1.md (+ figures_ov1/) from the measurement files (then run scripts/md_to_pdf.py)."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, cv2
ROOT = Path(__file__).resolve().parents[2]; RP = ROOT / "result_reporting"; FG = RP / "figures_ov1"; FG.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
tune = J(ROOT / "artifacts/reports/diag_v12_metrics_ov1_sign.json"); dev = J(ROOT / "artifacts/reports/diag_v12_metrics_ov1_sign_devtest.json")
e2e = J(ROOT / "artifacts/reports/metrics_ov1_e2e.json"); parts = J(ROOT / "cache/ov1/e2e_parts.json")
face = J(ROOT / "cache/ov1/face_fer2013.json"); tts = J(ROOT / "cache/ov1/tts.json")
L = [json.loads(l) for l in open(ROOT / "cache/ov1/stage_rows.jsonl", encoding="utf-8")]
live = J(ROOT / "models/model-v12/config.json").get("live", {})
f3 = lambda x: "—" if x is None else f"{x:.3f}"
f2 = lambda x: "—" if x is None else f"{x:.2f}"
P = lambda v, q: float(np.percentile([x for x in v if x is not None], q))

# ---------------- figures
CL = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
cm = np.array(face["A_ensemble"]["confusion"], float); cmn = cm / cm.sum(1, keepdims=True)
ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax[0].text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > .5 else "black")
ax[0].set_xticks(range(7)); ax[0].set_xticklabels(CL, rotation=45, ha="right"); ax[0].set_yticks(range(7)); ax[0].set_yticklabels(CL)
ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].set_title("Face - confusion (row-normalised), A: ensemble")
x = np.arange(7); w_ = .38
ax[1].bar(x - w_ / 2, [face["A_ensemble"]["per_class"][c]["recall"] for c in CL], w_, label="recall", color="#2b5cab")
ax[1].bar(x + w_ / 2, [face["A_ensemble"]["per_class"][c]["precision"] for c in CL], w_, label="precision", color="#e0a030")
ax[1].set_xticks(x); ax[1].set_xticklabels(CL, rotation=45, ha="right"); ax[1].set_ylim(0, 1); ax[1].legend(); ax[1].set_title("Face - per-class recall / precision")
plt.tight_layout(); plt.savefig(FG / "face_confusion.png", dpi=130); plt.close()
cv2.imwrite(str(FG / "face_samples.png"), np.vstack([cv2.imread(str(ROOT / "cache/ov1/face_samples" / f"{c}.png")) for c in CL]))
R = [r for r in L if not r["llm"]]
st = {k: [r["timings"][k] for r in R] for k in ("schema_ms", "tagger_ms", "spotting_ms", "face_ms", "language_ms")}
fig, ax = plt.subplots(figsize=(8, 3.6)); names = ["schema", "tagger", "spotting", "face cues", "language"]; cols = ["#999", "#2b5cab", "#e0a030", "#5a9", "#c55"]
left = 0
for k, n, c in zip(st, names, cols):
    v = np.median(st[k]); ax.barh(0, v, left=left, color=c, label=f"{n} {v:.0f} ms"); left += v
ax.set_yticks([]); ax.set_xlabel("ms (p50, server compute per utterance)"); ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.25)); ax.set_title("Sign API stage breakdown (p50)")
plt.tight_layout(); plt.savefig(FG / "latency_stages.png", dpi=130); plt.close()
dur = np.array([r["dur_s"] for r in R]); rt = np.array([r["rt_ms"] for r in R]); sl = np.polyfit(dur, rt, 1)
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.scatter(dur, rt, s=14); xx = np.linspace(dur.min(), dur.max(), 2); ax.plot(xx, sl[0] * xx + sl[1], "r")
ax.set_xlabel("utterance length (s)"); ax.set_ylabel("/v1/translate round-trip (ms)"); ax.set_title(f"about {sl[1]:.0f} ms + {sl[0]:.0f} ms per second of signing")
plt.tight_layout(); plt.savefig(FG / "latency_vs_len.png", dpi=130); plt.close()

# ---------------- numbers
def setrow(d, n):
    m = d["sets"][n]; return f"| {n} | {m['n']} | {f3(m['WER'])} | {f3(m['displayed_WER'])} | {f3(m.get('R1'))} | {f3(m.get('R5'))} | {f3(m.get('acc_prec'))} | {f3(m.get('acc_cover'))} | {f3(m.get('AUROC'))} | {f3(m.get('ECE'))} |"
head = "| set | n | WER (all reads) | WER (shown only) | top-1 | top-5 | precision of accepted | share accepted | AUROC | ECE |\n|---|---|---|---|---|---|---|---|---|---|"
sign_tune = "\n".join(setrow(tune, n) for n in ("t51_tune_x1.0", "t51_tune_x1.5", "t51_tune_x2.0", "iso_tune", "flu_tune", "nsig_dev", "w_t51_tune", "w_iso_tune"))
sign_dev = "\n".join(setrow(dev, n) for n in ("t51_test_x1.0", "t51_test_x1.5", "t51_test_x2.0", "iso_test", "flu_test", "w_t51_test", "w_iso_test"))
sent = "\n".join(f"| {d} {n} | {f2(m.get('BLEU'))} | {f2(m.get('sentence_BLEU'))} | {f2(m.get('chrF'))} | {f3(m.get('empty_sentence_share'))} |"
                 for d, dd in (("tune", tune), ("dev-test", dev)) for n, m in dd["sets"].items() if "BLEU" in m)
mp = {"tune": tune["matched_precision"]["pooled"], "dev-test": dev["matched_precision"]["pooled"]}
S = e2e["systems"]["v12"]; ab = S["ablations"]; sp = S["speech_elevenlabs"]
er = lambda name, m: f"| {name} | {m['n']} | {m['BLEU4']:.2f} | {m['sentence_BLEU']:.1f} | {m['chrF']:.1f} | {m['ROUGE1']:.3f} | {m['ROUGEL']:.3f} | {m['METEOR']:.3f} | {m['WER']:.3f} | {m['CER']:.3f} | {m['exact']:.3f} |"
e2e_tab = "\n".join([er("ทั้งหมด (60 ประโยค)", S), er("TSL51 (ประโยคแม่แบบ, คนใหม่)", parts["tsl51_blind"]), er("Royal Institute (ประโยคธรรมชาติ, คนใหม่)", parts["rid_blind"]),
                     er("ablation: ใช้เฉลย gloss + rules", ab["oracle_gloss_rules"]), er("ablation: top-1 ไม่ผ่านประตู", ab["top1_no_acceptance"]), er("ablation: เฉพาะคำที่ accepted", ab["accepted_only_words"])])
fc = lambda k: "\n".join(f"| {c} | {face[k]['per_class'][c]['n']} | {face[k]['per_class'][c]['precision']:.3f} | {face[k]['per_class'][c]['recall']:.3f} | {face[k]['per_class'][c]['f1']:.3f} |" for c in CL)
tb = tts["summary"]
tts_rows = "\n".join(f"| {g} | {v['n']} | {v['CER']:.3f} | {v['WER']:.3f} | {v['exact']:.2f} | {v['audio_s']:.2f} | {v['chars_per_s']:.1f} | {v['f0_mean']:.0f} | {v['f0_std']:.0f} | {v['rms']:.3f} |" for g, v in tb.items())
nr = [x for x in tts["rows"] if x["group"].startswith("neutral")]; w = np.array([x["wall_ms"] for x in nr]); a = np.array([x["audio_s"] for x in nr]); tl = np.polyfit(a, w, 1)
tq = [r["tts"] for r in R if r["tts"] and "ms" in r["tts"]]
lat = lambda v: f"{P(v,50):.0f} | {P(v,90):.0f} | {P(v,95):.0f} | {np.mean([x for x in v if x is not None]):.0f}"
lat_tab = "\n".join(f"| {n} | {len([x for x in v if x is not None])} | {lat(v)} |" for n, v in [
    ("sign-api: schema", st["schema_ms"]), ("sign-api: tagger (BiGRU, per-frame)", st["tagger_ms"]), ("sign-api: spotting (reader + decoder)", st["spotting_ms"]),
    ("sign-api: face cues (blendshape)", st["face_ms"]), ("sign-api: language (rules / LLM gate)", st["language_ms"]), ("**sign-api total (server compute)**", [r["timings"]["total_ms"] for r in R]),
    ("**/v1/translate round-trip via gateway**", [r["rt_ms"] for r in R]), ("Face picture branch /v1/face (5 crops, 96 px B2 + head)", [r["face_ms"] for r in R]),
    ("TTS /v1/speak, new sentence, emotion voice (stage script)", [t["ms"] for t in tq]), ("TTS /v1/speak, new sentence, neutral (tts_eval)", list(w))])
dur_p50 = P([r["dur_s"] for r in R], 50)
emax = max(tb[g]["CER"] for g in tb if g.startswith("emo_"))
t1, t2 = parts["tsl51_blind"], parts["rid_blind"]
md = f"""# ThaiSLM — Performance โดยรวม (metrics-ov1)

วัดเมื่อ 26 พ.ย. 2026 บน `main` @ `70f27b5` (v12 + Face v2 ravhead + TTS emotion mix) · **วัดอย่างเดียว ไม่ปรับโมเดล/พารามิเตอร์ใดๆ**
เครื่องวัด: Windows 11, CPU (sign model บน ONNX Runtime ใน docker), RTX 2050 4 GB (TTS) · เครื่องมือ: `scripts/metrics_ov1/` + ตัววัดเดิมของโปรเจกต์
(`diagnose v12`, `e2e-eval`, `merge_v12/stage_latency.py`) — ข้อมูลดิบ: `artifacts/reports/*metrics_ov1*`, `cache/ov1/`

## 0. สรุปหนึ่งหน้า

| ส่วน | ตัวชี้วัดหลัก | ค่าที่วัดได้ |
|---|---|---|
| **ทั้งระบบ (Forward, ผู้ทำท่าที่ไม่เคยเห็น)** | BLEU-4 · chrF++ · WER | ประโยคแม่แบบ TSL51: **{t1['BLEU4']:.1f} · {t1['chrF']:.1f} · {t1['WER']:.2f}** ; ประโยคธรรมชาติ Royal Institute: **{t2['BLEU4']:.1f} · {t2['chrF']:.1f} · {t2['WER']:.2f}** ; รวม 60 ประโยค: {S['BLEU4']:.2f} · {S['chrF']:.1f} · {S['WER']:.2f} |
| **Sign recognition** | WER ประโยคต่อเนื่อง (TSL51) / คำเดี่ยว | TUNE {tune['sets']['t51_tune_x1.0']['WER']:.3f} / {tune['sets']['iso_tune']['WER']:.3f} · dev-test {dev['sets']['t51_test_x1.0']['WER']:.3f} / {dev['sets']['iso_test']['WER']:.3f} ; คำที่แสดงแม่น {tune['sets']['t51_tune_x1.0']['acc_prec']:.1%} แต่แสดงได้ ~{tune['sets']['t51_tune_x1.0']['acc_cover']:.0%} ของคำ |
| **Face model** | acc / macro-F1 (FER2013 test, 7 คลาส) | ensemble {face['A_ensemble']['acc']:.3f} / {face['A_ensemble']['macro_f1']:.3f} ; (RAVDESS leave-actors-out ที่บันทึกไว้: macro-F1 0.723) |
| **TTS** | ASR-CER ของเสียงที่สังเคราะห์ | ชาย {tb['neutral_male']['CER']:.3f} · หญิง {tb['neutral_female']['CER']:.3f} · ทุกอารมณ์ ≤ {emax:.3f} |
| **Latency** | p50 / p90 (utterance ยาว p50 ~{dur_p50:.1f} วิ) | ข้อความออกหลังจบท่า ≈ **{P([r['rt_ms'] for r in R],50)/1000:.2f} / {P([r['rt_ms'] for r in R],90)/1000:.2f} วิ** ; เสียงเพิ่มอีก ≈ {P([t['ms'] for t in tq],50)/1000:.1f} วิ (เสียงมีอารมณ์) |

**ข้อสังเกตหลัก**
1. ระบบแม่นมากเมื่อ "คำถูกแสดงแล้ว" (precision ~96–98 %) แต่ **แสดงคำได้เพียง ~40 % ของคำทั้งหมด** (ที่เหลือเป็น [?]/ไม่แน่ใจ) — นี่คือคอขวดของ BLEU/WER ทั้งระบบ
2. กับ **ผู้ทำท่าที่ไม่เคยเห็น + ประโยคธรรมชาติยาว (Royal Institute)** แทบอ่านไม่ได้ (WER {t2['WER']:.2f}, BLEU 0) — ระบบรู้จักคำเดี่ยว/ประโยคแม่แบบ ยังไม่ใช่ภาษามือธรรมชาติอิสระ
3. Latency ฝั่ง server เพิ่มตามความยาวท่า (~{sl[1]:.0f} ms + {sl[0]:.0f} ms ต่อวินาที) และเสียง TTS ใหม่ใช้ ~2–3 วิ → "ได้ยินเสียง" ช้ากว่า "เห็นข้อความ" ราว 2–3 วิ
4. Face: ตรวจ happy/surprise/disgust ได้ดี, **fear/sad/angry อ่อน**; ภาพ FER2013 เป็นโดเมนต่างจากกล้องจริง จึงเป็นขอบล่าง

## 1. Overall System (Forward: landmarks → sign → face → ประโยค → เสียง)

เครื่องมือ `python main.py e2e-eval` (ชุดตรึง `e2e_v12`: 66 คลิปจากคน BLIND ที่โมเดลไม่เคยเห็น — TSL51 30, Royal Institute 30, negative 6 คลิปที่ไม่ได้ทำท่า).
ข้อความ = **สิ่งที่ผลิตภัณฑ์จะพูดจริง** (คำที่ผ่านเกณฑ์ ≥ 0.8; คำที่อ่านไม่ได้เป็นช่วงเว้น "…"), LLM ปิด (rules), tokenization pythainlp newmm, BLEU = sacrebleu

| ชุด | n | BLEU-4 | sentence-BLEU | chrF++ | ROUGE-1 | ROUGE-L | METEOR | WER | CER | exact |
|---|---|---|---|---|---|---|---|---|---|---|
{e2e_tab}

* ผลตรงกับรอบ 15 พ.ย. ทุกตัวเลข (ซ้ำได้) · พูดออกเสียง {S['speech_produced']:.1%}, ไม่พูดเลย {S['empty']:.1%} · **คลิปที่ไม่ได้ทำท่าพูดผิด {S['negative_spoken_rate']:.0%}** (0/6) · ถูกต้องเรื่องประโยคคำถาม {S['question_accuracy']:.0%} (n={S['question_n']} เล็กมาก)
* ablation ชี้ว่าคอขวดคือ "การอ่านคำ + ประตูยอมรับ": ถ้าได้คำเฉลยครบ BLEU-4 = {ab['oracle_gloss_rules']['BLEU4']:.1f}; การปิดประตูให้ BLEU/WER ดีขึ้นเล็กน้อย แต่ **คลิปที่ไม่ได้ทำท่าถูกพูดผิด 83 %** จึงไม่ควรปิด
* ลำดับคำ: ผลลัพธ์ TSL51 มักอยู่ในลำดับ TSL ("กรุงเทพ แฟน เที่ยว ชอบ") ซึ่งตัวเรียบเรียง rules ยังไม่จัดเป็นไทยเสมอ → BLEU-4 ถูกลดด้วยลำดับคำ
* เสียง (TTS → ASR ElevenLabs scribe_v2, n={sp['n']}): CER เทียบข้อความที่ส่งเข้า TTS = **{sp['ASR_CER_vs_TTS']:.3f}** (WER {sp['ASR_WER_vs_TTS']:.3f}); เทียบประโยคเฉลย CER {sp['ASR_CER_vs_GT']:.3f} → ความผิดพลาดมาจากการอ่านท่า ไม่ใช่จากเสียง · เพดานเสียง (TTS(เฉลย)→ASR, n=20) CER {e2e['floor_tts_gt_asr']['CER']:.3f}
* เวลาออฟไลน์: RTF การรู้จำ {S['RTF_recognition']:.3f}; compute p50/p90 {S['compute_ms_p50']:.0f}/{S['compute_ms_p90']:.0f} ms ต่อ utterance (CPU)

## 2. Sign recognition (โมเดล v12; `diagnose v12`, ไม่แตะชุด BLIND)

"คำที่แสดง" = ผ่านเกณฑ์ calibrated P ≥ 0.874; WER (all reads) = ทุกช่วงนับเป็นคำ top-1; WER (shown only) = นับเฉพาะคำที่แสดง (คำที่ไม่แน่ใจนับเป็นการลบ)

### 2.1 TUNE sets
{head}
{sign_tune}

### 2.2 Dev-test sets (ไม่ใช้ตอนปรับค่า)
{head}
{sign_dev}

* ชุด `w_*` = โดเมนเว็บ (บันทึกจากกล้องเว็บจริง)
* **คำที่ถูกแสดง ณ ความแม่นยำระดับ v10**: TUNE {mp['tune']['correct_accepted_at_target']:.3f} (precision {mp['tune']['own_P_precision']:.3f}, coverage {mp['tune']['coverage_at_target']:.3f}); dev-test {mp['dev-test']['correct_accepted_at_target']:.3f} (precision {mp['dev-test']['own_P_precision']:.3f}, coverage {mp['dev-test']['coverage_at_target']:.3f})
* ไม่ได้ทำท่า: คำที่โผล่ต่อ 10 วิ — TUNE {tune['sets']['idle_tune']['idle_accepted_words_per_10s']:.3f}, dev-test {dev['sets']['idle_test']['idle_accepted_words_per_10s']:.3f} (เว็บ {tune['sets']['w_idle_tune']['idle_accepted_words_per_10s']:.3f} / {dev['sets']['w_idle_test']['idle_accepted_words_per_10s']:.3f}); คำเกินท้ายคลิป (tail) {tune['sets']['tail_tune']['tail_false_accept']:.3f} / {dev['sets']['tail_test']['tail_false_accept']:.3f}
* ตัวเลข TUNE ตรงกับ baseline ที่ตรึงไว้ (`artifacts/baselines/v12/v12.json`) → การวัดซ้ำได้
* คนใหม่ (`nsig_dev`, n=35) top-1 {tune['sets']['nsig_dev']['R1']:.3f}; `w_iso` (คำเดี่ยวจากกล้องเว็บ) top-1 เพียง {tune['sets']['w_iso_tune']['R1']:.2f} / {dev['sets']['w_iso_test']['R1']:.2f} (n เล็ก) — การเปลี่ยนโดเมน/กล้อง เป็นจุดอ่อน

### 2.3 คุณภาพประโยคที่เรียบเรียง (rules, LLM ปิด) เทียบแม่แบบ TSL51
| set | BLEU-4 | sentence-BLEU | chrF++ | ประโยคว่าง |
|---|---|---|---|---|
{sent}

## 3. Face model (face-model-ravhead-v1: EfficientNet-B0 48 px + HSEmotion B2 96 px + head + neutral prior)

**วัดใหม่ครั้งนี้:** FER2013 test ทั้งชุด (n = {face['n']} รูป, 7 คลาส) ผ่านโมเดลที่ deploy (ONNX), 3 มุมมอง:
A = ensemble ระดับเฟรม + deployment prior (ตัวหลัก) · B = A + RAVDESS picture-head เมื่อป้อนรูปเดียว (head ออกแบบสำหรับหน้าต่าง 2 วิ จึงไม่เหมาะกับรูปนิ่ง) · C = สมาชิก 48 px อย่างเดียว

| มุมมอง | accuracy | macro-F1 | unknown rate | acc เมื่อตอบ | coverage |
|---|---|---|---|---|---|
| A ensemble | {face['A_ensemble']['acc']:.3f} | {face['A_ensemble']['macro_f1']:.3f} | {face['A_ensemble']['unknown_rate']:.3f} | {face['A_ensemble']['acc_on_answered']:.3f} | {face['A_ensemble']['coverage']:.3f} |
| B ensemble + head (รูปเดียว) | {face['B_ensemble_head']['acc']:.3f} | {face['B_ensemble_head']['macro_f1']:.3f} | {face['B_ensemble_head']['unknown_rate']:.3f} | {face['B_ensemble_head']['acc_on_answered']:.3f} | {face['B_ensemble_head']['coverage']:.3f} |
| C สมาชิก 48 px | {face['C_member48_only']['acc']:.3f} | {face['C_member48_only']['macro_f1']:.3f} | — | — | — |

### 3.1 รายคลาส — A (ensemble)
| class | n | precision | recall | F1 |
|---|---|---|---|---|
{fc('A_ensemble')}

### 3.2 รายคลาส — B (ensemble + head, รูปเดียว)
| class | n | precision | recall | F1 |
|---|---|---|---|---|
{fc('B_ensemble_head')}

![face confusion](figures_ov1/face_confusion.png)

### 3.3 ตัวอย่างรายคลาส
แต่ละแถว = 1 คลาสจริง (angry, disgust, fear, happy, sad, surprise, neutral จากบนลงล่าง): 4 รูปแรกทายถูก (กรอบเขียว) + 4 รูปทายผิด (กรอบแดง) พร้อมคลาสที่ทายและความมั่นใจ (มุมมอง B); เลือกแบบกระจายสม่ำเสมอ ไม่ได้คัดสวย
![face samples](figures_ov1/face_samples.png)

### 3.4 ค่าที่บันทึกไว้ (ไม่ได้วัดซ้ำรอบนี้ — วิดีโอ RAVDESS ไม่อยู่ในเครื่อง)
จาก `model_card.json`: RAVDESS 24 นักแสดง, leave-actors-out — clips macro-F1 **0.723** (acc 0.726); recall รายคลาส neutral .809 · happy .875 · sad .594 · angry .734 · fear .635 · disgust .906 · surprise .484; คลิปผู้ทำท่าของทีมที่หน้านิ่ง แสดงอารมณ์เท็จ 3.9 % ของเฟรม.
**อ่านผล:** FER2013 ยากกว่าโดเมนใช้งานจริง (ภาพ 48 px, ป้ายกำกับมีสัญญาณรบกวน) และ neutral prior ทำให้ neutral recall สูงแต่ precision ต่ำ (ดูดคลาสอื่นเข้ามา) — เป็นเจตนาของระบบเพราะผู้ทำท่ามักหน้านิ่ง

## 4. TTS (Speech-model-v4-TTS ผ่าน gateway ของ docker)

ชุดวัด: 23 ประโยคไทยคงที่ × เสียงชาย/หญิง (neutral); 4 ประโยค × 7 อารมณ์ (ชาย, intensity 0.5) → ถอดกลับด้วย ASR ElevenLabs scribe_v2 ({tts['asr_calls']} calls ตลอดสคริปต์) → CER/WER เทียบข้อความอินพุต · อะคูสติก: F0 เฉลี่ย (Hz), F0 std, RMS, ตัวอักษร/วินาที

| กลุ่ม | n | ASR-CER | ASR-WER | ถอดตรงเป๊ะ | ความยาวเสียง (วิ) | อักษร/วิ | F0 mean | F0 std | RMS |
|---|---|---|---|---|---|---|---|---|---|
{tts_rows}

* ความชัด: CER ชาย {tb['neutral_male']['CER']:.3f} / หญิง {tb['neutral_female']['CER']:.3f}; ที่พลาดคือประโยคสั้นมาก ("ขอน้ำหน่อย") และ "ไปทานข้าวด้วยกันมั้ย" — ASR ตัดคำท้าย
* อารมณ์: ทุกอารมณ์ถอดได้เกือบสมบูรณ์ (CER ≈ 0) → เสียงอารมณ์ไม่ทำให้ฟังยาก; โปรโซดีเปลี่ยนจริง — F0 สูงขึ้นใน happy/fear/surprise/angry (≈ 148–155 Hz เทียบ neutral {tb['emo_neutral']['f0_mean']:.0f}), sad ช้าและเบากว่า (อักษร/วิ {tb['emo_sad']['chars_per_s']:.1f}, RMS {tb['emo_sad']['rms']:.3f})
* **ข้อจำกัด:** เป็นตัวชี้วัดอัตโนมัติ ไม่ใช่ MOS/การฟังของคน และไม่ได้ตรวจว่า "อารมณ์ที่ได้ยินตรงกับที่สั่ง"; แค่ 4 ประโยคต่ออารมณ์ ความแปรปรวนสูง

## 5. Latency (แต่ละส่วน)

วัดในสแต็ก docker ผ่าน gateway :8080 โดยเล่นซ้ำ utterance ที่บันทึกจากกล้องเว็บ (landmarks) — {len(R)} utterance (ความยาว p50 {dur_p50:.1f} วิ, p90 {P([r['dur_s'] for r in R],90):.1f} วิ); หน่วย ms

| ส่วน | n | p50 | p90 | p95 | mean |
|---|---|---|---|---|---|
{lat_tab}

![stages](figures_ov1/latency_stages.png)
![len](figures_ov1/latency_vs_len.png)

* TTS ประโยคใหม่ (ไม่ถูก cache) ≈ **{tl[1]/1000:.2f} s + {tl[0]/1000:.2f} s ต่อวินาทีของเสียง** (RTF ≈ {np.sum(w)/1000/np.sum(a):.2f}); ประโยคซ้ำเร็วมาก (cache ~0.45 s). เวลาที่ "เสียงพร้อม" (ข้อความ + TTS ใหม่) ≈ p50 {(P([r['rt_ms'] for r in R],50)+P([t['ms'] for t in tq],50))/1000:.1f} วิหลังส่ง utterance (ไม่รวม tail ของโหมดสด)
* **ไม่อยู่ในตัวเลข:** MediaPipe ในเบราว์เซอร์, เครือข่าย, และกติกาจบ utterance ของโหมดสด (รอมือหมด tail {live.get('tail_ms')} ms, pre-roll {live.get('preroll_ms')} ms) ซึ่งบวกเข้ากับ "ความรู้สึกช้า" บนเว็บ · ใบหน้าใช้ crop สังเคราะห์ (ไม่เก็บภาพจริง) จึงวัดเวลาของโมเดลเท่านั้น
* เทียบ baseline หลัง merge (17 พ.ย., สคริปต์เดียวกัน): tagger 0.54 s, spotting 0.38–0.42 s, ข้อความ ≈ 1.0 s, TTS 1.57 s → **รอบนี้ช้ากว่า ~1.6×** (tagger p50 {P(st['tagger_ms'],50)/1000:.2f} s, spotting {P(st['spotting_ms'],50)/1000:.2f} s, round-trip {P([r['rt_ms'] for r in R],50)/1000:.2f} s). ชุด utterance รอบนี้ยาวกว่าและเครื่องไม่ได้ว่างเต็มที่ (มีโปรแกรมอื่นเปิดอยู่; ไม่ได้ควบคุม) — **ยังไม่ได้แยกสาเหตุ** ควรวัดซ้ำบนเครื่องว่างก่อนสรุปว่าถดถอย
* ชั้น LLM ปิดเป็นค่าเริ่มต้น: ใน {len(R)} utterance มี {sum(1 for r in R if r['provider']=='rules')} ที่ผ่าน rules composer, {sum(1 for r in R if r['provider']=='none')} ไม่มีคำพอ — ไม่มีรายการใช้ LLM จริง
* utterance #62 (9.9 วิ) ได้ 503 จาก gateway หนึ่งครั้ง จึงหยุดชุดวัดที่ 61/69 (ไม่ได้สืบสาเหตุ)

## 6. ข้อจำกัดของรอบนี้
* ไม่ได้วัด "ประสบการณ์เว็บสดจริง" (เจ้าของวัดเอง) — ตัวเลขทั้งระบบมาจากวิดีโอ/landmarks ที่บันทึกไว้
* ชุด e2e มี 60 ประโยค (30+30, ผู้ทำท่าใหม่ 4 คน) เล็ก ช่วงความเชื่อมั่นกว้าง; TSL51 เป็นแม่แบบสั้น ส่วน Royal Institute เป็นประโยคธรรมชาติ คนละระดับความยาก
* Face: RAVDESS และคลิปผู้ทำท่าจริงไม่ได้วัดซ้ำ (ใช้ค่าจาก model card); TTS: ไม่มีการฟังโดยมนุษย์
* ASR ElevenLabs เป็นบริการภายนอก — ส่งเฉพาะเสียงสังเคราะห์จากประโยคทดสอบ (ไม่ใช่ข้อมูลผู้ใช้); ผลส่วนใหญ่ของ e2e มาจาก cache ของรอบก่อน
"""

# ---------------- threshold study (none / 0.5 / 0.8)
st_ = J(ROOT / "cache/ov1/sign_thr.json"); et = J(ROOT / "cache/ov1/e2e_thr.json"); fp = np.load(ROOT / "cache/ov1/face_probs.npz")
TN = [("none", "ไม่ตั้ง threshold"), ("0.5", "0.5"), ("0.8", "0.8 (ค่าเริ่มต้นของเว็บ)")]
pc = lambda x: "—" if x is None else f"{x:.1%}"
sign_thr_tab = "| set | threshold | WER (คำที่แสดง) | precision ของคำที่แสดง | สัดส่วน segment ที่แสดง | คำถูกที่แสดง / คำอ้างอิง | คำผิดที่แสดง/utt | BLEU-4 | chrF++ |\n|---|---|---|---|---|---|---|---|---|\n"
for key in ("tune:t51_tune_x1.0", "tune:iso_tune", "tune:flu_tune", "tune:w_t51_tune", "tune:w_iso_tune", "devtest:t51_test_x1.0", "devtest:iso_test", "devtest:flu_test", "devtest:w_t51_test"):
    if key not in st_: continue
    for tn, lab in TN + [("0.874", "0.874 (accepted)")]:
        m = st_[key][tn]
        sign_thr_tab += f"| {key.replace('tune:','').replace('devtest:','')} | {lab} | {f3(m['WER'])} | {pc(m['precision'])} | {pc(m['share_shown'])} | {pc(m['coverage'])} | {m['wrong_per_utt']:.2f} | {f2(m.get('BLEU4'))} | {f2(m.get('chrF'))} |\n"
def e2et(part):
    rows = ""
    for tn, lab in TN:
        m = et[tn][part]; sp_ = et[tn].get("speech", {})
        rows += f"| {lab} | {m['n']} | {m['BLEU4']:.2f} | {m['sentence_BLEU']:.1f} | {m['chrF']:.1f} | {m['ROUGE1']:.3f} | {m['METEOR']:.3f} | {m['WER']:.3f} | {m['CER']:.3f} | {m['exact']:.3f} | {m['speech_produced']:.1%} |\n"
    return rows
e2e_hdr = "| threshold | n | BLEU-4 | sent-BLEU | chrF++ | ROUGE-1 | METEOR | WER | CER | exact | มีเสียงพูด |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
e2e_sp = "| threshold | คำที่แสดง/segment | คลิปไม่ทำท่าที่พูดผิด | ASR-CER เทียบข้อความที่ส่ง TTS | ASR-CER เทียบเฉลย | ASR-WER เทียบเฉลย | ความยาวเสียงเฉลี่ย (วิ) | n |\n|---|---|---|---|---|---|---|---|\n"
for tn, lab in TN:
    sp_ = et[tn]["speech"]
    e2e_sp += f"| {lab} | {et[tn]['shown_share']:.1%} | {et[tn]['negative_spoken']}/{et[tn]['negative_n']} | {sp_['CER_vs_TTS']:.3f} | {sp_['CER_vs_GT']:.3f} | {sp_['WER_vs_GT']:.3f} | {sp_['audio_s']:.2f} | {sp_['n']} |\n"
def fthr(Q, y):
    res = {}
    for tn, t in (("none", 0.0), ("0.5", 0.5), ("0.8", 0.8)):
        pred = Q.argmax(1); ans = Q.max(1) >= t
        pcm = {}
        for k, c in enumerate(CL):
            rec = ((pred == k) & ans & (y == k)).sum() / max((y == k).sum(), 1)
            prc = ((pred == k) & ans & (y == k)).sum() / max(((pred == k) & ans).sum(), 1)
            pcm[c] = (rec, prc, ans[y == k].mean())
        f1 = np.mean([2 * r * p / max(r + p, 1e-9) for r, p, _ in pcm.values()])
        res[tn] = dict(cov=ans.mean(), acc_ans=(pred[ans] == y[ans]).mean() if ans.any() else float("nan"), acc_all=((pred == y) & ans).mean(), f1=f1, pcm=pcm)
    return res
FA, FB = fthr(fp["P"], fp["y"]), fthr(fp["PH"], fp["y"])
face_thr_tab = "| มุมมอง | threshold (confidence) | coverage (ตอบ) | acc เมื่อตอบ | acc ทั้งชุด (ไม่ตอบ = ผิด) | macro-F1 (ไม่ตอบ = ผิด) |\n|---|---|---|---|---|---|\n"
for nm, F in (("A ensemble", FA), ("B + head", FB)):
    for tn, lab in TN:
        r = F[tn]; face_thr_tab += f"| {nm} | {lab} | {r['cov']:.1%} | {r['acc_ans']:.3f} | {r['acc_all']:.3f} | {r['f1']:.3f} |\n"
face_cls_tab = "| class | " + " | ".join(f"recall / precision / ตอบ @{tn}" for tn, _ in TN) + " |\n|---|---|---|---|\n"
for c in CL:
    face_cls_tab += f"| {c} | " + " | ".join("{:.2f} / {:.2f} / {:.0%}".format(*FA[tn]["pcm"][c]) for tn, _ in TN) + " |\n"
dau = {tn: et[tn]["speech"]["audio_s"] for tn, _ in TN}
sum_rows = ""
for tn, lab in TN:
    m = et[tn]["all"]; g = st_["tune:t51_tune_x1.0"][tn]; r = FA[tn]
    sum_rows += f"| {lab} | {m['BLEU4']:.2f} / {m['chrF']:.1f} / {m['WER']:.3f} | {et[tn]['negative_spoken']}/{et[tn]['negative_n']} | {pc(g['precision'])} / {pc(g['share_shown'])} / {g['WER']:.3f} | {r['cov']:.1%} / {r['acc_ans']:.3f} | {dau[tn]:.2f} วิ |" + chr(10)
thr_md = f"""## A. เทียบ 3 ระดับ threshold: ไม่ตั้ง · 0.5 · 0.8

ความหมายของ threshold ในแต่ละส่วน (ค่าเริ่มต้นของผลิตภัณฑ์ = **0.8**; เกณฑ์ "accepted" ภายในคือ P ≥ 0.874):
* **Sign / ทั้งระบบ:** ใช้ calibrated P(correct) ของแต่ละ segment — *ไม่ตั้ง* = แสดง/พูดทุกคำ top-1 ที่ decoder ตัดได้ (ไม่มี "…"); 0.5 / 0.8 = แสดง/พูดเฉพาะคำที่ P ≥ ค่านั้น ส่วนที่เหลือเป็นช่วงเว้น "…" (ตรรกะเดียวกับ `speak_min_p` ของเว็บ)
* **Face:** ใช้ความมั่นใจ (max probability) ของคลาสที่ทาย — *ไม่ตั้ง* = ตอบทุกเฟรม; ต่ำกว่า threshold = "unknown" (ไม่นับว่าถูก) · ตัวเลขนี้ **ไม่รวม** กฎ unknown เดิมของระบบ (min_conf 0.45 / margin) เพื่อให้เทียบกันได้สะอาด
* **TTS / Latency:** ไม่มี threshold ของตัวเอง — threshold ของ sign เปลี่ยน *ข้อความที่ถูกพูด* (จึงเปลี่ยนความยาวเสียง/เวลา TTS) ดูผลรวมในข้อ A.3

**สรุปเทียบ 3 ระดับ (ตัวเลขหลักอย่างละส่วน; ข้อ 0–6 ด้านล่างรายงานที่ค่าเริ่มต้น = 0.8 / accepted)**

| threshold | e2e BLEU-4 / chrF++ / WER (60 ประโยค) | พูดผิดในคลิปไม่ทำท่า | Sign t51 TUNE: precision / shown / WER | Face A: coverage / acc เมื่อตอบ | ความยาวเสียงเฉลี่ย |
|---|---|---|---|---|---|
{sum_rows}
### A.1 Sign recognition (คำที่แสดง ณ แต่ละ threshold)
{sign_thr_tab}
อ่านผล: ยิ่ง threshold สูง precision ของคำที่แสดงยิ่งสูง (t51 TUNE: 73.7 % → 92.7 % → 97.6 %) และคำผิดที่แสดงต่อ utterance ลดลงมาก (0.84 → 0.15 → 0.04) แต่สัดส่วนคำที่แสดงลดลง (100 % → 64 % → 53 %) จึงมี **WER ของคำที่แสดงสูงขึ้น** ในแทบทุกชุด (ยกเว้นคำเดี่ยว iso/w_iso ที่ 0.5 ดีกว่า 'ไม่ตั้ง' เล็กน้อย) เพราะ WER นับคำที่ถูกซ่อนเป็นการลบ — เป็นการแลกระหว่าง "พูดผิด" กับ "ไม่พูด" ไม่ใช่การดีขึ้นล้วนๆ · BLEU-4/chrF++ ในตารางนี้คำนวณจากคำที่แสดง **ต่อกันตรงๆ** (ไม่ผ่านตัวเรียบเรียงประโยค) จึงไม่เท่ากับตัวเลขในข้อ 2.3/A.2; ที่ 0.874 BLEU-4 ของ TUNE เป็น 0 เพราะเหลือคำน้อยเกินไป

### A.2 ทั้งระบบ (e2e, ผู้ทำท่าที่ไม่เคยเห็น; ข้อความที่พูด)
**รวม 60 ประโยค**
{e2e_hdr}{e2et('all')}
**TSL51 (ประโยคแม่แบบ, n=30)**
{e2e_hdr}{e2et('tsl51_blind')}
**Royal Institute (ประโยคธรรมชาติ, n=30)**
{e2e_hdr}{e2et('rid_blind')}

### A.3 เสียงพูดและคลิปที่ไม่ได้ทำท่า ณ แต่ละ threshold
{e2e_sp}
* ไม่ตั้ง threshold: ทุกคลิปมีเสียงพูด และ BLEU-4 / chrF++ / ROUGE / METEOR รวมสูงสุด (เพราะได้คำเดาที่ถูกบางส่วน) แต่ WER รวมแย่สุด ({et['none']['all']['WER']:.3f} เทียบ {et['0.5']['all']['WER']:.3f} ที่ 0.5) และ **คลิปที่ไม่ได้ทำท่าถูกพูดออกมา {et['none']['negative_spoken']}/{et['none']['negative_n']}** → เป็นเหตุผลที่เว็บต้องมี threshold
* ประโยคแม่แบบ TSL51: BLEU-4 เพิ่มตาม threshold ({et['none']['tsl51_blind']['BLEU4']:.1f} → {et['0.5']['tsl51_blind']['BLEU4']:.1f} → {et['0.8']['tsl51_blind']['BLEU4']:.1f}) แต่ chrF++ ลดลง ({et['none']['tsl51_blind']['chrF']:.1f} → {et['0.5']['tsl51_blind']['chrF']:.1f} → {et['0.8']['tsl51_blind']['chrF']:.1f}) — ตัวชี้วัดสองตัวชี้คนละทาง ชุดเล็ก (n=30) จึงอย่าสรุปว่าระดับใดดีกว่าอย่างมีนัยสำคัญ; ประโยคธรรมชาติ Royal Institute แทบอ่านไม่ได้ทุกระดับ (BLEU-4 ≤ 0.5)
* 0.5 และ 0.8: คลิปที่ไม่ได้ทำท่าไม่ถูกพูดเลย (0/6, n เล็ก); ผลรวมที่ 0.5 ดีกว่า 0.8 เล็กน้อย (BLEU-4 {et['0.5']['all']['BLEU4']:.2f} เทียบ {et['0.8']['all']['BLEU4']:.2f}) แต่ความต่างอยู่ในช่วงความไม่แน่นอนของชุด n=60 — ยังไม่มีหลักฐานพอให้เปลี่ยนค่าเริ่มต้น
* เสียงสั้นลงตาม threshold (เฉลี่ย {dau['none']:.2f} → {dau['0.5']:.2f} → {dau['0.8']:.2f} วิ) → เวลา TTS ลดลงตามสูตร ≈ 1.75 s + 0.25 s ต่อวินาทีของเสียง
* ASR-CER เทียบข้อความที่ส่ง TTS เกือบเท่ากันทุกระดับ (≈ 0.07–0.09) → threshold ไม่กระทบความชัดของเสียง

### A.4 Face model (FER2013 test, n = {face['n']}) ณ แต่ละ threshold ของความมั่นใจ
{face_thr_tab}
รายคลาส — มุมมอง A (recall / precision / สัดส่วนที่ "ตอบ"; recall นับเฉพาะที่ตอบถูก):

{face_cls_tab}
อ่านผล: threshold สูงขึ้นทำให้ coverage ลดลงมาก แต่ accuracy เมื่อตอบเพิ่มขึ้น (A: 0.606 → 0.704 → 0.844). **มุมมอง A ที่ 0.8 ตอบเพียง 8.7 % และ happy = 0 %** เพราะการเฉลี่ยความน่าจะเป็นของสองสมาชิก + neutral prior ทำให้ความมั่นใจต่อเฟรมแทบไม่ถึง 0.8 — จึงเป็นค่าที่ไม่เหมาะกับ ensemble ระดับเฟรม (ตัว head ซึ่งเฉลี่ยตามหน้าต่างให้ความมั่นใจสูงกว่า: B ตอบ 56.6 % ที่ 0.8); ในผลิตภัณฑ์ใช้กฎ unknown (conf ≥ 0.45 + margin) และการทำให้เรียบตามเวลา ไม่ใช่ threshold เดียว

"""
md = md.replace("## 1. Overall System", thr_md + "## 1. Overall System", 1)

(RP / "metrics-ov1.md").write_text(md, encoding="utf-8")
print("written", len(md))
