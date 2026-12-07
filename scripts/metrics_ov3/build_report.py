"""metrics-ov3 report builder: artifacts/reports/metrics_ov3_*.json (+ the recorded ov1/ov2/opt3/Go measurements, each with its date)
-> result_reporting/end2end-metrics/metrics-ov3.md (+ figures), then scripts/md_to_pdf.py -> metrics-ov3.pdf"""
import json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
R = lambda n: json.loads((ROOT / "artifacts/reports" / n).read_text(encoding="utf-8"))
slr, sysr, un, pf = R("metrics_ov3_slr.json"), R("metrics_ov3_sys.json"), R("metrics_ov3_slt_unseen.json"), R("metrics_ov3_perf.json")
tt, sk = R("metrics_ov3_tts.json"), R("metrics_ov3_soak.json")
sk_rss = [x["rss_gb"] for x in sk["passes"]]; sk_p50 = [x["p50"] for x in sk["passes"]]
S = sysr["sets"]
p = lambda x, d=1: f"{x*100:.{d}f}" if x is not None else "—"
ci = lambda m: f"{m['top1_ci'][0]*100:.0f}–{m['top1_ci'][1]*100:.0f}"
def row(name, m): return f"| {name} | {m['n']} | **{p(m['top1'])}** ({ci(m)}) | **{p(m['top5'])}** | {m.get('words','—')} | {m.get('signers','—')} |" if m.get("n") else f"| {name} | 0 | — | — | — | — |"
t = S["t51_test_x1.0"]; tu = S["t51_tune_x1.0"]; slt = t["SLT"]; ub, rid = un["tsl51_blind"], un["rid_blind"]
T = lambda d: f"{d['BLEU-1']:.1f} / {d['BLEU-2']:.1f} / {d['BLEU-4']:.1f} / {d['chrF++']:.1f}"
f = S.get("flu_test", {}); iso = S.get("iso_test", {}); ns = S.get("nsig_dev", {}); wt = S.get("w_t51_test", {})
ti = t["tIoU"]
md = f"""# ThaiSLM — Metrics สรุป (metrics-ov3)

วัดเมื่อ 6 ธ.ค. 2026 · **Sign v12 (ไม่ปรับโมเดลใดๆ)**, Face ravhead-v1, TTS v4 · เครื่อง: Ryzen 5 7535HS, RTX 2050 4 GB, CPU ONNX Runtime
รอบนี้ตั้งใจ "ลดจำนวนตัวเลข": เหลือเฉพาะตัวชี้วัดหลัก 6 กลุ่มตามที่กำหนด แล้วจัดใหม่เป็น 4 Track · วิธีวัด/สคริปต์: `scripts/metrics_ov3/` · ข้อมูลดิบ: `artifacts/reports/metrics_ov3_*.json`

## 0. Scorecard (ตัวเลขหลักอย่างละบรรทัด)

| กลุ่ม | ตัวชี้วัดหลัก | ค่า | ชุดที่วัด / หมายเหตุ |
|---|---|---|---|
| **SLR · คำเดี่ยว** | Top-1 / Top-5 (ทุกคำ) | **{p(slr['overall']['ALL']['top1'])} / {p(slr['overall']['ALL']['top5'])} %** | TH_SL + TTRS + TSL-ONE-S, ผู้ทำท่าที่ไม่เคยเห็น, n={slr['overall']['ALL']['n']} |
| | แยกชุด Top-1 / Top-5 | TH_SL **{p(slr['overall']['TH_SL']['top1'])}/{p(slr['overall']['TH_SL']['top5'])}** · TTRS **{p(slr['overall']['TTRS']['top1'])}/{p(slr['overall']['TTRS']['top5'])}** · TSL-ONE-S **{p(slr['overall']['TSL-ONE-S']['top1'])}/{p(slr['overall']['TSL-ONE-S']['top5'])}** | ชุดที่ผู้ทำท่าน้อยคน → CI กว้าง (ดูข้อ 1) |
| **SLR · ประโยค** | WER (TSL51, อ่านทุกท่า) | **{t['WER_all_reads']:.3f}** [{t['WER_ci95'][0]:.2f}–{t['WER_ci95'][1]:.2f}] | dev-test n={t['n']} · tune {tu['WER_all_reads']:.3f} (n={tu['n']}) |
| **SLT** | BLEU-1 / 2 / 4 · chrF++ (หลัง LLM เรียงคำ) | **{T(slt['llm_reorder_all_words'])}** | TSL51 dev-test n={t['n']} |
| | ผู้ทำท่าใหม่ TSL51 / ประโยคธรรมชาติ | {T(ub['llm_reorder_all_words'])} / {T(rid['llm_reorder_all_words'])} | n=30 / n=30 |
| **Sign Spotting** | Temporal IoU เฉลี่ยต่อคำจริง | **{ti['mean_per_gold_word']:.2f}** (เฉพาะที่ตรวจพบ {ti['mean_when_detected']:.2f}) | TSL51 dev-test; recall@0.5 = {p(ti['recall_at_05'],0)} % |
| **Sign-to-Speech** | ASR-WER / ASR-CER (เทียบข้อความที่ส่งเข้า TTS) | **{tt['all']['WER']:.3f} / {tt['all']['CER']:.3f}** | ElevenLabs scribe_v2, ประโยคมาตรฐาน 46 เสียง (วัดสดรอบนี้) · e2e 53 ประโยคที่ระบบพูด: 0.113 / 0.082 · MOS: ชุดฟังพร้อมแล้ว (รอผู้ฟัง) |
| **System** | latency ของ sign service p50 / p90 | **{pf['latency_ms']['p50']/1000:.2f} / {pf['latency_ms']['p90']/1000:.2f} s**, RTF {pf['RTF']['pooled']:.2f} | n={pf['n']} utterance ในเครื่อง (ไม่รวมเบราว์เซอร์/เครือข่าย; บนเว็บจริงข้อความขึ้นจอ ≈ 2.1–2.3 s หลังลดมือ), failure {p(pf['failure_rate'])} % |

**อ่านภาพรวม (3 ข้อ)**
1. **คำที่มีผู้ทำท่าหลายคนอ่านได้ดี, คำที่มีไม่กี่คนอ่านไม่ได้** — Top-1 ของ TSL-ONE-S (ผู้ทำท่า 8 คน, ศัพท์ 184 คำ) {p(slr['overall']['TSL-ONE-S']['top1'],0)} % แต่ TH_SL/TTRS (คำเฉพาะ ~7,900 คำ ส่วนใหญ่มีผู้ทำท่า 1–2 คน) เหลือ ~{p(slr['overall']['TH_SL']['top1'],0)}–{p(slr['overall']['TTRS']['top1'],0)} % → ตัวเลข "รวม" ขึ้นกับว่าชุดไหนมีเยอะ จึงต้องดูแยก Track
2. **การเรียงคำใหม่ด้วย LLM คือตัวแปรใหญ่ของ SLT**: BLEU-4 TSL51 {slt['raw_order_all_words']['BLEU-4']:.1f} → {slt['llm_reorder_all_words']['BLEU-4']:.1f} (ผู้ทำท่าใหม่ {ub['raw_order_all_words']['BLEU-4']:.1f} → {ub['llm_reorder_all_words']['BLEU-4']:.1f}) ทั้งที่คำที่อ่านได้ชุดเดียวกัน; ประโยคธรรมชาติไม่ดีขึ้น (BLEU-4 {rid['llm_reorder_all_words']['BLEU-4']:.1f}) เพราะคำที่อ่านได้ผิด/ขาด ไม่ใช่เรื่องลำดับ
3. **เสียงไม่ใช่คอขวด** (CER เทียบอินพุต 0.08) — ความผิดพลาดของ end-to-end มาจากการอ่านท่าและตัวกรองความมั่นใจ

## 1. SLR — Isolated Accuracy (TH_SL · TTRS · TSL-ONE-S)

**โปรโตคอล:** ค้นคืนแบบ held-out **signer** — คลิป query เป็นผู้ทำท่าที่ไม่เคยอยู่ใน bank/การเทรน (role val+test), bank = clip ของผู้ทำท่า train, คะแนน = ค่าเฉลี่ย top-2 ความเหมือนต่อคำ; นับเฉพาะคำที่มีตัวอย่างใน bank ≥ 1. encoder = `models/model-v12/encoder.pt` (embed ซ้ำ 120 clip ใน bank ตรงกับค่าที่เก็บ cos ≥ {slr['bank_vs_reembed_cos_min']:.3f}). CI = bootstrap 95 % ระดับคลิป

| ชุด | n | Top-1 % (CI) | Top-5 % | คำ | ผู้ทำท่า |
|---|---|---|---|---|---|
{row('TH_SL', slr['overall']['TH_SL'])}
{row('TTRS', slr['overall']['TTRS'])}
{row('TSL-ONE-S', slr['overall']['TSL-ONE-S'])}
{row('**รวม (pooled)**', slr['overall']['ALL'])}

![isolated](../figures_ov3/slr_isolated.png)

* **รวมแบบ pooled ถูกถ่วงด้วย TSL-ONE-S** (n={slr['overall']['TSL-ONE-S']['n']} จาก {slr['overall']['ALL']['n']}); ตัวเลขที่เปรียบเทียบข้ามชุดได้ยุติธรรมกว่าคือรายชุด
* val ใช้เลือก checkpoint ของ encoder ตอนเทรน (ไม่ได้ปรับ weight) — จึงแสดง test-only แยกด้วย:  TH_SL {p(slr['overall_test_only']['TH_SL']['top1'])} / TTRS {p(slr['overall_test_only']['TTRS']['top1'])} / TSL-ONE-S {p(slr['overall_test_only']['TSL-ONE-S']['top1'])} — ตรงกับรายงานเดิม (v7 encoder = reader หลักของ v12: 12.2 / 20.2 / 85.7)
* **WER (TSL51, ระดับท่าในประโยค, อ่านทุกท่า — ไม่กรองด้วยความมั่นใจ):** dev-test **{t['WER_all_reads']:.3f}** (CI {t['WER_ci95'][0]:.2f}–{t['WER_ci95'][1]:.2f}, n={t['n']}) · tune {tu['WER_all_reads']:.3f} (n={tu['n']}) · โดเมนเว็บ (w_t51_test) {wt.get('WER_all_reads',float('nan')):.3f} · fluent synthetic {f.get('WER_all_reads',float('nan')):.3f}. ถ้าแสดงเฉพาะคำที่ผ่านเกณฑ์ผลิตภัณฑ์ (P ≥ 0.8) WER = {t['WER_gate0.8']:.3f} เพราะคำที่ถูกซ่อนนับเป็นการลบ (แสดง {p(t['share_shown_gate0.8'],0)} % ของท่า, precision ของคำที่แสดง {p(t['accepted_precision'])} %)

## 2. SLT — Sign Language Translation

ตัวเลือกที่ล็อกไว้ทุก experiment: tokenizer **pythainlp newmm** (ตัดช่องว่าง, ไม่ normalize เพิ่ม) · BLEU = sacrebleu corpus, `tokenize=none`, `max_ngram_order` 1/2/4 · chrF++ = char n-gram + word-order 2 บนข้อความไม่เว้นวรรค · reference = ประโยคไทยของเทมเพลต TSL51 (`tsl51_thai_sentences.json`) / ประโยคเฉลยของ Royal Institute
**ภาษามือไทย (TSL) เรียงคำต่างจากไทย** (เช่น "กรุงเทพ แฟน เที่ยว ชอบ" → "แฟนชอบเที่ยวกรุงเทพ") จึงให้ **LLM (gpt-4.1-mini, temperature 0) เรียงคำใหม่ก่อนวัดเสมอ** — เรียงอย่างเดียว ห้ามเพิ่ม/ลด/แก้คำ; validator ตรวจว่าผลเป็น permutation ของคำเดิม ไม่ผ่านก็คงลำดับเดิม · คอลัมน์ "ดิบ" แสดงเพื่อให้เห็นผลของการเรียงเท่านั้น (ไม่ใช่ตัวเลขหลัก)

| ชุด | n | การประมวลผล | BLEU-1 | BLEU-2 | BLEU-4 | chrF++ | exact % |
|---|---|---|---|---|---|---|---|
| TSL51 dev-test (ผู้ทำท่าเดียว) | {t['n']} | **LLM เรียงคำ · ทุกท่า** | **{slt['llm_reorder_all_words']['BLEU-1']:.1f}** | **{slt['llm_reorder_all_words']['BLEU-2']:.1f}** | **{slt['llm_reorder_all_words']['BLEU-4']:.1f}** | **{slt['llm_reorder_all_words']['chrF++']:.1f}** | {p(slt['llm_reorder_all_words']['exact'])} |
| | | ดิบ (ลำดับท่า) | {slt['raw_order_all_words']['BLEU-1']:.1f} | {slt['raw_order_all_words']['BLEU-2']:.1f} | {slt['raw_order_all_words']['BLEU-4']:.1f} | {slt['raw_order_all_words']['chrF++']:.1f} | {p(slt['raw_order_all_words']['exact'])} |
| | | LLM เรียง · เฉพาะคำ P≥0.8 (ตามผลิตภัณฑ์) | {slt['llm_reorder_gate0.8']['BLEU-1']:.1f} | {slt['llm_reorder_gate0.8']['BLEU-2']:.1f} | {slt['llm_reorder_gate0.8']['BLEU-4']:.1f} | {slt['llm_reorder_gate0.8']['chrF++']:.1f} | {p(slt['llm_reorder_gate0.8']['exact'])} |
| | | เพดาน: คำเฉลย → LLM เรียง | {slt['oracle_gloss_llm_reorder']['BLEU-1']:.1f} | {slt['oracle_gloss_llm_reorder']['BLEU-2']:.1f} | {slt['oracle_gloss_llm_reorder']['BLEU-4']:.1f} | {slt['oracle_gloss_llm_reorder']['chrF++']:.1f} | {p(slt['oracle_gloss_llm_reorder']['exact'])} |
| TSL51 ผู้ทำท่าใหม่ (BLIND) | 30 | **LLM เรียงคำ · ทุกท่า** | **{ub['llm_reorder_all_words']['BLEU-1']:.1f}** | **{ub['llm_reorder_all_words']['BLEU-2']:.1f}** | **{ub['llm_reorder_all_words']['BLEU-4']:.1f}** | **{ub['llm_reorder_all_words']['chrF++']:.1f}** | {p(ub['llm_reorder_all_words']['exact'])} |
| | | ดิบ | {ub['raw_order_all_words']['BLEU-1']:.1f} | {ub['raw_order_all_words']['BLEU-2']:.1f} | {ub['raw_order_all_words']['BLEU-4']:.1f} | {ub['raw_order_all_words']['chrF++']:.1f} | {p(ub['raw_order_all_words']['exact'])} |
| ประโยคธรรมชาติ Royal Institute (ผู้ทำท่าใหม่) | 30 | **LLM เรียงคำ · ทุกท่า** | **{rid['llm_reorder_all_words']['BLEU-1']:.1f}** | **{rid['llm_reorder_all_words']['BLEU-2']:.1f}** | **{rid['llm_reorder_all_words']['BLEU-4']:.1f}** | **{rid['llm_reorder_all_words']['chrF++']:.1f}** | {p(rid['llm_reorder_all_words']['exact'])} |

![slt](../figures_ov3/slt_reorder.png)

* "ทุกท่า" = นำคำ top-1 ของทุก segment มาเรียง (ไม่มีเกณฑ์) เพื่อวัดคุณภาพการแปลล้วน; ตัวเลือก "P≥0.8" คือสิ่งที่ผู้ใช้เห็นจริง (คำไม่แน่ใจหายไป → BLEU-1 ตก)
* เพดาน (คำเฉลยทุกคำ → LLM) ต่ำกว่า 100 เพราะ reference บางประโยคมีอนุภาคที่ TSL ไม่มีคำ (เช่น "กับ") และเราห้าม LLM เติมคำ
* ชุด "ผู้ทำท่าใหม่" เคยถูกเปิดดูตอน v11 → อ่านเป็นขอบบน; ชุดธรรมชาติ n=30 มี CI กว้างมาก

## 3. Sign Spotting / Temporal Localization

tIoU = overlap ของช่วงเวลา segment ที่ระบบตัดได้กับช่วงจริงของคำ (ระดับเฟรม 25 fps; คำที่ไม่มี segment ซ้อนเลก = 0). gold span มาจากการประกอบประโยคจากคลิปคำที่ตัดช่วงแล้ว (ไม่ใช่การติดป้ายมือบนวิดีโอธรรมชาติ)

| ชุด | n คำจริง | **mean tIoU** | mean tIoU (เฉพาะที่ตรวจพบ) | Recall@0.3 | Recall@0.5 | Recall@0.7 | F1@0.5 |
|---|---|---|---|---|---|---|---|
""" + "\n".join(
    f"| {nm} | {S[k]['tIoU']['n_gold']} | **{S[k]['tIoU']['mean_per_gold_word']:.2f}** | {S[k]['tIoU']['mean_when_detected']:.2f} | {p(S[k]['tIoU']['recall_at_03'],0)} % | {p(S[k]['tIoU']['recall_at_05'],0)} % | {p(S[k]['tIoU']['recall_at_07'],0)} % | {S[k]['tIoU']['F1_at_05']:.2f} |"
    for k, nm in (("t51_test_x1.0", "TSL51 dev-test"), ("t51_tune_x1.0", "TSL51 tune"), ("w_t51_test", "TSL51 โดเมนเว็บ (กล้องเว็บจริง)"), ("flu_test", "ประโยค fluent (synthetic, ท่าต่อเนื่อง)")) if k in S and "tIoU" in S[k]) + f"""

* ตำแหน่ง "พอใช้" (ส่วนใหญ่ IoU ≥ 0.3) แต่ **ขอบเขตแม่นเฟรมต่ำ** (Recall@0.7 ราว 40 %) — ไม่ค่อยกระทบ WER เพราะคำถูกระบุจาก embedding ของทั้งช่วง

## 4. Sign-to-Speech

| ตัวชี้วัด | ค่า | ที่มา / ชุด |
|---|---|---|
| **ASR-WER / ASR-CER** เทียบข้อความที่ส่งเข้า TTS (ประโยคมาตรฐาน 23 × 2 เสียง) | **{tt['all']['WER']:.3f} / {tt['all']['CER']:.3f}** · ชาย {tt['male']['WER']:.3f}/{tt['male']['CER']:.3f} · หญิง {tt['female']['WER']:.3f}/{tt['female']['CER']:.3f} · ถอดตรงเป๊ะ {p(tt['all']['exact'],0)} % | ElevenLabs scribe_v2 · **วัดสด 6 ธ.ค.** บน TTS v4 (GPU) |
| ASR-WER / CER ของ "เสียงที่ระบบพูดจริง" (ผ่านท่า → ข้อความ → เสียง) | 0.113 / 0.082 (n=53) · เทียบเฉลย 0.685 / 0.652 | e2e 26 พ.ย. — ส่วนต่างจากเฉลยคือความผิดของการอ่านท่า ไม่ใช่เสียง |
| **MOS** | **ยังไม่มีคะแนน** — ชุดฟังพร้อมใช้ | `mos_pack/`: 20 ประโยค × 2 เสียง (สุ่มลำดับ ปิดชื่อเสียง) เปิด `mos_test.html` → ให้คะแนน 1–5 → ดาวน์โหลด CSV → `python mos_score.py *.csv` ได้ MOS ± CI ต่อเสียง (แนะนำ ≥ 10 ผู้ฟัง) |

TTS v4 หลัง torch.compile (3 ธ.ค.) ไม่เปลี่ยนคุณภาพ: CER 0.043 = 0.043 บน 256 คลิป (Whisper-th-medium)

## 5. System Performance

**ส่วน sign service** วัดสดรอบนี้ (replay landmarks ของผู้ใช้จริง {pf['n']} utterance, in-process ONNX Runtime บน CPU) · ส่วน TTS/เว็บ/มือถือใช้ค่าล่าสุดที่วัดไว้ (ระบุวันที่) เพราะ Docker/GPU stack ไม่ได้เปิดรอบนี้

| ตัวชี้วัด | ค่า | หมายเหตุ |
|---|---|---|
| **End-to-end latency** (landmarks เข้า → ข้อความออก) | p50 **{pf['latency_ms']['p50']:,.0f}** · p90 {pf['latency_ms']['p90']:,.0f} · p95 {pf['latency_ms']['p95']:,.0f} ms | utterance ยาว p50 {pf['input_s']['p50']:.1f} s · ไม่รวม MediaPipe/เครือข่าย |
| ข้อความขึ้นจอหลังลดมือ (เว็บ Live) | ≈ 2.1–2.3 s | latency_opt3, 3 ธ.ค. (Chrome จริง) |
| เสียงเริ่มพูด (ประโยคใหม่) | ≈ ข้อความ + 0.9 s (TTS p50 862 ms) | latency_opt3, 3 ธ.ค. |
| **RTF** sign recognition = เวลาประมวลผล / ความยาววิดีโอ | **{pf['RTF']['pooled']:.2f}** (p50 {pf['RTF']['p50']:.2f}) | วัดสดรอบนี้ |
| **RTF** TTS = เวลาสร้างเสียง / ความยาวเสียง | **{tt['all']['RTF_pooled']:.2f}** (ชาย {tt['male']['RTF_pooled']:.2f}, หญิง {tt['female']['RTF_pooled']:.2f}; p50 {tt['all']['gen_ms_p50']:.0f} ms/ประโยค, เสียงเฉลี่ย {tt['all']['audio_s_mean']:.1f} s) | วัดสด: เรียก model โดยตรงบน {tt['gpu']} (eager, ไม่ใช้ torch.compile ของ service; service หลัง compile เร็วกว่า ~28 %) |
| **Throughput** | {pf['concurrency_in_process']['1']['throughput_req_s']:.2f} req/s (1 ผู้ใช้) → {pf['concurrency_in_process']['2']['throughput_req_s']:.2f} (2) → {pf['concurrency_in_process']['4']['throughput_req_s']:.2f} (4 พร้อมกัน) | in-process; docker + Go front door: 0.87 req/s (1 worker) → 1.06 (2 workers), 3 ผู้ใช้ |
| **Failure rate** | replay {pf['failures']}/{pf['n']} · soak {sk['requests']} request ต่อเนื่อง {sk['minutes']:.0f} นาที: **{sk['failures']} ล้มเหลว ({p(sk['failure_rate'])} %)** · ฆ่า worker กลางงาน (docker): 69/71 สำเร็จ (97.2 %) | วัดสด (in-process) + go_adoption_v1 |
| **Resource** CPU / RAM / GPU | CPU ≈ {pf['cpu_pct_of_machine']*pf['cpu_cores']/100:.1f} core เฉลี่ย ({pf['cpu_pct_of_machine']:.0f} % ของ {pf['cpu_cores']} threads) · RAM sign process {pf['rss_gb_peak']:.1f} GB (soak: {sk_rss[0]:.2f} → {sk_rss[-1]:.2f} GB หลัง {sk['requests']} request = ไม่รั่วเด่นชัด; latency p50 {sk_p50[0]:.0f} → {sk_p50[-1]:.0f} ms) · docker stack 3.4–5.6 GB · **GPU (TTS)** VRAM peak {tt['gpu_peak_mb']:.0f} MB บน RTX 2050 4 GB | วัดสด + go_adoption_v1 |
| **Battery** | **ยังไม่ได้วัด** — ต้องใช้โทรศัพท์จริง (ไม่มีเครื่องในรอบนี้; อยู่ในงานค้างของ Flutter v2) | — |

![perf](../figures_ov3/perf.png)

## 6. แยกตาม Track

**นิยาม** — Track 1 Core Vocabulary = 328 คำสนทนาประจำวัน (v12 daily vocabulary, `data_coverage_matrix_v12.csv`) แบ่ง tier ตามจำนวนผู้ทำท่าต่อคำใน bank: **Platinum ≥ 10 คน (38 คำ) · Gold 5–9 (54) · Silver ≤ 4 (236)** *(เกณฑ์ tier นี้ตั้งโดยผู้วัดจากจำนวนผู้ทำท่า เพราะไม่พบนิยาม Platinum/Gold/Silver/Bronze ในโปรเจกต์ — ถ้ามีนิยามของทีม ให้แจ้งเพื่อคำนวณใหม่)* · Track 2 Open-set = คำนอก 328 คำ (Bronze, ~9,500 คำ) · Track 3 = ประโยคต่อเนื่อง · Track 4 = ระบบทั้งแอป

### Track 1 — Core Vocabulary (328 คำ)
| ตัวชี้วัด | Platinum | Gold | Silver | **รวม 328** |
|---|---|---|---|---|
| Isolated Top-1 % (n) | {p(slr['tiers']['Platinum']['ALL']['top1'])} ({slr['tiers']['Platinum']['ALL']['n']}) | {p(slr['tiers']['Gold']['ALL']['top1'])} ({slr['tiers']['Gold']['ALL']['n']}) | {p(slr['tiers']['Silver']['ALL']['top1'])} ({slr['tiers']['Silver']['ALL']['n']}) | **{p(slr['track1']['ALL']['top1'])}** ({slr['track1']['ALL']['n']}) |
| Isolated Top-5 % | {p(slr['tiers']['Platinum']['ALL']['top5'])} | {p(slr['tiers']['Gold']['ALL']['top5'])} | {p(slr['tiers']['Silver']['ALL']['top5'])} | **{p(slr['track1']['ALL']['top5'])}** |
| ผ่าน pipeline เต็ม (iso_test: คำเดี่ยว + decoder, ผู้ทำท่า held-out) | — | — | — | Top-1 {p(iso.get('top1'))} / Top-5 {p(iso.get('top5'))} % (n={iso.get('n','—')}) |
| ผู้ทำท่าใหม่เต็มตัว (nsig_dev) | — | — | — | Top-1 {p(ns.get('top1'))} / Top-5 {p(ns.get('top5'))} % (n={ns.get('n','—')}) |

* ค่ารวมที่ระบุ Top-1 {p(slr['track1']['ALL']['top1'],0)} % **ส่วนใหญ่มาจาก TSL-ONE-S (304 จาก 369 clip)**; รายชุด: TH_SL {p(slr['track1']['TH_SL']['top1'],0)} % (n={slr['track1']['TH_SL']['n']}), TTRS {p(slr['track1']['TTRS']['top1'],0)} % (n={slr['track1']['TTRS']['n']}) — n เล็กมาก, tier Platinum เกือบทั้งหมดคือ TSL-ONE-S (tier ปนกับชุดข้อมูล → อย่าตีความ "ยิ่งผู้ทำท่ามากยิ่งแม่น" จากตารางนี้เพียงอย่างเดียว; ผล error-analysis เดิม: คำที่มี 1 คน ผิด 72 % → ≥ 10 คน ผิด 13 %)
* ครอบคลุมคำใน 328 ที่มีผู้ทำท่า held-out ให้วัดได้เพียง 79 คำ จึงยังไม่มีผลต่อคำครบทั้ง 328

### Track 2 — Open-set (Bronze: คำที่เหลือนอก 328)
| ชุด | n | Top-1 % | Top-5 % | คำ |
|---|---|---|---|---|
""" + "\n".join(f"| {n} | {slr['track2'][n]['n']} | **{p(slr['track2'][n]['top1'])}** ({ci(slr['track2'][n])}) | **{p(slr['track2'][n]['top5'])}** | {slr['track2'][n]['words']} |" for n in ("TH_SL", "TTRS", "TSL-ONE-S", "ALL")) + f"""

* candidate = คำทั้งหมดใน bank (~7,900 คำ; ตัวเลือก "เปิด" จริง) — ไม่จำกัดแค่ Bronze จึงเป็นตัวเลขที่เข้มกว่า closed-set
* **ประโยคธรรมชาติ (Royal Institute, ส่วนใหญ่คำนอก 328):** BLEU-4 {rid['llm_reorder_all_words']['BLEU-4']:.1f}, chrF++ {rid['llm_reorder_all_words']['chrF++']:.1f}; WER 0.93 → **ยังอ่านภาษามือเปิดคำศัพท์ไม่ได้** · คำที่ระบบ "ไม่รู้" ไม่ถูกปฏิเสธเสมอไป (AUROC แยกคำถูก/ผิด 0.79–0.89 บนคำใน bank)

### Track 3 — Continuous Translation
| ตัวชี้วัด | TSL51 dev-test | TSL51 ผู้ทำท่าใหม่ | ประโยคธรรมชาติ RI |
|---|---|---|---|
| WER ระดับท่า (อ่านทุกท่า) | **{t['WER_all_reads']:.3f}** | 0.539 (ข้อความ, ทุกคำ) | 0.93 |
| BLEU-1 / 2 / 4 (หลัง LLM เรียง) | {slt['llm_reorder_all_words']['BLEU-1']:.1f} / {slt['llm_reorder_all_words']['BLEU-2']:.1f} / {slt['llm_reorder_all_words']['BLEU-4']:.1f} | {ub['llm_reorder_all_words']['BLEU-1']:.1f} / {ub['llm_reorder_all_words']['BLEU-2']:.1f} / {ub['llm_reorder_all_words']['BLEU-4']:.1f} | {rid['llm_reorder_all_words']['BLEU-1']:.1f} / {rid['llm_reorder_all_words']['BLEU-2']:.1f} / {rid['llm_reorder_all_words']['BLEU-4']:.1f} |
| chrF++ | {slt['llm_reorder_all_words']['chrF++']:.1f} | {ub['llm_reorder_all_words']['chrF++']:.1f} | {rid['llm_reorder_all_words']['chrF++']:.1f} |
| mean tIoU / Recall@0.5 | {ti['mean_per_gold_word']:.2f} / {p(ti['recall_at_05'],0)} % | — | — |

### Track 4 — End-to-End Application
| ตัวชี้วัด | ค่า |
|---|---|
| ข้อความที่ผู้ใช้เห็น (ผลิตภัณฑ์, P≥0.8) · TSL51 ผู้ทำท่าใหม่ | BLEU-4 {ub['product_gate0_8_text']['BLEU-4']:.1f} · chrF++ {ub['product_gate0_8_text']['chrF++']:.1f} (รวมทั้งหมด 60 ประโยค BLEU-4 1.7, WER 0.72) |
| คลิปที่ไม่ได้ทำท่าถูกพูดผิด | 0/6 (ที่ P≥0.8) · ถ้าไม่มีเกณฑ์ 5/6 |
| ASR-WER / CER ของเสียง vs ข้อความ | {tt['all']['WER']:.3f} / {tt['all']['CER']:.3f} (ประโยคมาตรฐาน) · 0.113 / 0.082 (เสียงที่ระบบพูดจริง) |
| Latency sign service p50 / p90 | {pf['latency_ms']['p50']/1000:.2f} / {pf['latency_ms']['p90']/1000:.2f} s · RTF {pf['RTF']['pooled']:.2f} |
| ข้อความขึ้นจอหลังลดมือ / เสียงเริ่ม | ≈ 2.2 s / ≈ 3.1 s |
| Throughput · Failure | {pf['concurrency_in_process']['1']['throughput_req_s']:.2f} req/s (1) → {pf['concurrency_in_process']['4']['throughput_req_s']:.2f} (4 พร้อมกัน) · failure {p(sk['failure_rate'])} % ใน {sk['requests']} request |
| Resource | RAM ≈ {pf['rss_gb_peak']:.1f} GB process / 3.4–5.6 GB docker · VRAM TTS {tt['gpu_peak_mb']:.0f} MB · แบตเตอรี่ ยังไม่ได้วัด |

## 7. ข้อจำกัดของรอบนี้ (อ่านก่อนอ้างตัวเลข)

* **ตัวเลขหลักจาก held-out signer แต่ n เล็ก:** TH_SL มี test signer 1 คน, TTRS 3 คน → CI กว้าง (± 4–10 จุด); Track 1 ที่ผู้ทำท่าใหม่ของ TH_SL/TTRS มีเพียง {slr['track1']['TH_SL']['n']}/{slr['track1']['TTRS']['n']} clip
* **tier Platinum/Gold/Silver เป็นนิยามของผู้วัด** (จำนวนผู้ทำท่า) และ tier ปนกับชุดข้อมูล (Platinum ≈ TSL-ONE-S)
* **SLT ทั้งหมดเป็นเทมเพลต 62 ประโยค (TSL51)** + ประโยคธรรมชาติ 30 — ภาษามือสนทนาอิสระยังไม่มีชุดทดสอบ; "เพดานคำเฉลย → LLM" แสดงว่าลำดับ/อนุภาคทำให้ BLEU ไม่ถึง 100 แม้อ่านถูกทุกคำ
* **latency ฝั่งเว็บ/Chrome และ e2e บนผู้ทำท่าใหม่ ใช้ค่า 26 พ.ย. – 3 ธ.ค.** (ส่วนอ่านท่าไม่เปลี่ยน); **MOS รอผู้ฟัง** (ชุดฟังพร้อมที่ `mos_pack/`) และ **แบตเตอรี่ยังไม่ได้วัด**; soak เป็นการ replay ในเครื่อง ไม่ใช่ผู้ใช้จริงบนเว็บ
* LLM เรียงคำ (gpt-4.1-mini) ส่งเฉพาะรายการคำที่รู้จำได้ (ไม่มีข้อมูลผู้ใช้/ภาพ)
"""
out = ROOT / "result_reporting/end2end-metrics/metrics-ov3.md"
out.write_text(md, encoding="utf-8"); print("wrote", out)
subprocess.run([sys.executable, str(ROOT / "scripts/md_to_pdf.py"), str(out)], check=True)
