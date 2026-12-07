"""metrics-ov3 · sign WER, SLT (BLEU-1/2/4, chrF++ after LLM re-ordering) and spotting tIoU of v12 on the project's cached held-out sets.
Frozen model-v12 (Harness.use('v12')); nothing is tuned. -> artifacts/reports/metrics_ov3_sys.json
  tokenizer = pythainlp newmm (keep_whitespace False) everywhere; BLEU = sacrebleu corpus, tokenize none, max_ngram_order 1/2/4; chrF++ = word_order 2.
  LLM re-order = gpt-4.1-mini, temperature 0, REORDER ONLY (no word added / dropped; a validator rejects anything else -> input order kept).
"""
import sys, os, json, hashlib, time, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.append(str(ROOT / "cache" / "side_pkgs")); sys.path.append(str(ROOT / "cache" / "side_api"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import decision as D
from decision import Harness, load_set, score, aggregate
from modules.decode import wer
from modules.utils import PREP, read_json
import sacrebleu
from pythainlp.tokenize import word_tokenize

def tok(s): return [t for t in word_tokenize(str(s), engine="newmm", keep_whitespace=False) if t.strip()]
def tj(s): return " ".join(tok(s))

env = {}
for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    if "=" in l and not l.startswith("#"):
        k, v = l.split("=", 1); env[k.strip()] = v.strip().strip('"')
CACHE = ROOT / "cache" / "ov3_llm_cache.json"
cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
PROMPT = ("You receive Thai Sign Language (TSL) glosses recognised from ONE signed sentence, in signing order. TSL word order differs from Thai "
          "(e.g. time/object/place may come before the verb; question words and negation may come last). Re-order the words into the natural "
          "Thai word order of the sentence they express. STRICT: use exactly the given words, each exactly once; do not add, drop, replace or "
          "inflect any word. Output only the re-ordered Thai sentence, words joined without spaces.")
def llm_reorder(words):
    if len(words) < 2:
        return "".join(words)
    key = hashlib.sha1(json.dumps(words, ensure_ascii=False).encode()).hexdigest()
    if key not in cache:
        import httpx
        for attempt in range(3):
            try:
                r = httpx.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": "Bearer " + env["OPENAI_API_KEY"]},
                               json=dict(model=env.get("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0,
                                         messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": " | ".join(words)}]), timeout=60)
                r.raise_for_status(); cache[key] = r.json()["choices"][0]["message"]["content"].strip(); break
            except Exception as e:  # noqa
                print("llm err", type(e).__name__, flush=True); time.sleep(2)
        else:
            cache[key] = None
        CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    out = cache[key]
    flat = re.sub(r"[\s\.,!?]", "", out or "")
    if out and sorted(flat) == sorted("".join(words)) and sorted(w for w in words if w in flat) == sorted(words):   # permutation of the same characters
        return flat
    return "".join(words)                                               # validator failed -> keep signing order

def smetrics(hyps, refs):
    h = [tj(x) for x in hyps]; r = [tj(x) for x in refs]
    out = {}
    for n in (1, 2, 4):
        out[f"BLEU-{n}"] = round(sacrebleu.BLEU(max_ngram_order=n, tokenize="none").corpus_score(h, [r]).score, 2)
    out["chrF++"] = round(sacrebleu.corpus_chrf(["".join(x.split()) for x in h], [["".join(x.split()) for x in r]], word_order=2).score, 2)
    out["exact"] = round(float(np.mean([a.replace(" ", "") == b.replace(" ", "") for a, b in zip(h, r)])), 3)
    out["n"] = len(h)
    return out

def tiou(segs, gold):
    live = [s for s in segs if s["status"] != "transition"]
    best = []
    for g in gold:
        v = 0.0
        for s in live:
            i = max(0, min(s["f1"], g[1]) - max(s["f0"], g[0])); u = max(s["f1"], g[1]) - min(s["f0"], g[0])
            v = max(v, i / u if u > 0 else 0)
        best.append(v)
    return best

h = Harness(); h.use("v12")
ref_map = read_json(PREP / "params" / "tsl51_thai_sentences.json")
SETS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["t51_test_x1.0", "t51_tune_x1.0", "w_t51_test", "iso_test", "flu_test", "nsig_dev", "w_iso_test"]
res = {"sets": {}}
for name in SETS:
    t0 = time.time()
    try: rows = load_set(name)
    except Exception as e: print(name, "skip", e); continue
    S, segs_all = [], []
    for r in rows:
        segs = h.back(r["st"], r["bank"]); segs_all.append(segs); S.append(score(segs, r, h.vocab))
    agg = aggregate(S)
    o = dict(n=len(rows), WER_all_reads=agg["WER"], top1=agg.get("R1"), top5=agg.get("R5"), seg_F1=agg.get("seg_F1"), boundary_F1=agg.get("boundary_F1"),
             accepted_precision=agg.get("acc_ok", 0) / max(agg.get("acc", 1), 1))
    # product gate (calibrated P >= 0.8): hidden words are deletions
    wg, shown_n, tot = [], 0, 0
    for r, segs in zip(rows, segs_all):
        live = [s for s in segs if s["status"] != "transition"]
        sh = [s["nearest"] for s in live if (s.get("p_correct") or 0) >= 0.8]
        wg.append(wer(r["ref"], sh) if r["ref"] else float(len(sh) > 0)); shown_n += len(sh); tot += len(live)
    o["WER_gate0.8"] = float(np.mean(wg)); o["share_shown_gate0.8"] = shown_n / max(tot, 1)
    # bootstrap CI of the all-reads WER
    w = np.array([s["wer"] for s in S]); rng = np.random.RandomState(0)
    o["WER_ci95"] = [float(np.percentile([w[rng.randint(0, len(w), len(w))].mean() for _ in range(1000)], q)) for q in (2.5, 97.5)]
    # temporal localisation (rows with gold spans)
    if rows[0].get("gold"):
        allb, matched = [], []
        tp5 = npred = nref = 0
        for r, segs in zip(rows, segs_all):
            b = tiou(segs, r["gold"]); allb += b; matched += [x for x in b if x > 0]
            live = [s for s in segs if s["status"] != "transition"]
            used = set()
            for s in live:
                bj, bv = None, 0
                for j, g in enumerate(r["gold"]):
                    i = max(0, min(s["f1"], g[1]) - max(s["f0"], g[0])); u = max(s["f1"], g[1]) - min(s["f0"], g[0]); v = i / u if u else 0
                    if j not in used and v > bv: bj, bv = j, v
                if bv >= 0.5: used.add(bj); tp5 += 1
            npred += len(live); nref += len(r["gold"])
        P, R = tp5 / max(npred, 1), tp5 / max(nref, 1)
        o["tIoU"] = dict(mean_per_gold_word=float(np.mean(allb)), mean_when_detected=float(np.mean(matched)) if matched else None,
                         recall_at_03=float(np.mean(np.array(allb) >= 0.3)), recall_at_05=float(np.mean(np.array(allb) >= 0.5)),
                         recall_at_07=float(np.mean(np.array(allb) >= 0.7)), P_at_05=P, R_at_05=R, F1_at_05=2 * P * R / max(P + R, 1e-9), n_gold=nref, n_pred=npred)
    # SLT on TSL51 sentence sets
    if name.startswith(("t51", "w_t51")):
        hyp_raw, hyp_llm, hyp_gate, hyp_gate_llm, hyp_orc, refs = [], [], [], [], [], []
        for r, segs in zip(rows, segs_all):
            ref = ref_map.get(" ".join(sorted(r["ref"]))) or ref_map.get(" ".join(r["ref"]))
            if not ref: continue
            live = [s for s in segs if s["status"] != "transition"]
            allw = [s["nearest"] for s in live]; gw = [s["nearest"] for s in live if (s.get("p_correct") or 0) >= 0.8]
            refs.append(ref); hyp_raw.append("".join(allw)); hyp_llm.append(llm_reorder(allw))
            hyp_gate.append("".join(gw)); hyp_gate_llm.append(llm_reorder(gw)); hyp_orc.append(llm_reorder(list(r["ref"])))
        o["SLT"] = {"raw_order_all_words": smetrics(hyp_raw, refs), "llm_reorder_all_words": smetrics(hyp_llm, refs),
                    "raw_order_gate0.8": smetrics(hyp_gate, refs), "llm_reorder_gate0.8": smetrics(hyp_gate_llm, refs),
                    "oracle_gloss_llm_reorder": smetrics(hyp_orc, refs)}
        o["SLT_examples"] = [dict(ref=a, raw=b, llm=c) for a, b, c in list(zip(refs, hyp_raw, hyp_llm))[:6]]
    res["sets"][name] = o
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k not in ("SLT", "SLT_examples", "tIoU", "WER_ci95")}, "(%.0fs)" % (time.time() - t0), flush=True)
    if "SLT" in o: print("   SLT", json.dumps(o["SLT"], ensure_ascii=False), flush=True)
    if "tIoU" in o: print("   tIoU", {k: round(v, 3) for k, v in o["tIoU"].items()}, flush=True)
    (ROOT / "artifacts/reports/metrics_ov3_sys.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
