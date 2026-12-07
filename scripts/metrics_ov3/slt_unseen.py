"""metrics-ov3 · SLT on UNSEEN signers (e2e set: TSL51 templates n=30 by BLIND people, Royal Institute natural sentences n=30) from the v12
e2e rows (artifacts/reports/metrics_ov1_e2e.jsonl; model unchanged since): top-1 words in signing order -> LLM re-order (same prompt/validator as
sys_eval.py) -> BLEU-1/2/4 + chrF++ (newmm, locked). -> artifacts/reports/metrics_ov3_slt_unseen.json"""
import sys, json, hashlib, re, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.append(str(ROOT / "cache" / "side_pkgs")); sys.path.append(str(ROOT / "cache" / "side_api"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, sacrebleu, httpx
from pythainlp.tokenize import word_tokenize
src = sys.argv[1] if len(sys.argv) > 1 else "artifacts/reports/metrics_ov1_e2e.jsonl"
rows = [json.loads(l) for l in open(ROOT / src, encoding="utf-8")]
env = {}
for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    if "=" in l and not l.startswith("#"):
        k, v = l.split("=", 1); env[k.strip()] = v.strip().strip('"')
PROMPT = ("You receive Thai Sign Language (TSL) glosses recognised from ONE signed sentence, in signing order. TSL word order differs from Thai "
          "(e.g. time/object/place may come before the verb; question words and negation may come last). Re-order the words into the natural "
          "Thai word order of the sentence they express. STRICT: use exactly the given words, each exactly once; do not add, drop, replace or "
          "inflect any word. Output only the re-ordered Thai sentence, words joined without spaces.")
CF = ROOT / "cache" / "ov3_llm_cache_unseen.json"
cache = json.loads(CF.read_text(encoding="utf-8")) if CF.exists() else {}
def tj(s): return " ".join(t for t in word_tokenize(str(s), engine="newmm", keep_whitespace=False) if t.strip())
def reorder(words):
    if len(words) < 2: return "".join(words)
    key = hashlib.sha1(json.dumps(words, ensure_ascii=False).encode()).hexdigest()
    if key not in cache:
        for _ in range(3):
            try:
                r = httpx.post("https://api.openai.com/v1/chat/completions", headers={"Authorization": "Bearer " + env["OPENAI_API_KEY"]},
                               json=dict(model=env.get("OPENAI_MODEL", "gpt-4.1-mini"), temperature=0,
                                         messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": " | ".join(words)}]), timeout=60)
                r.raise_for_status(); cache[key] = r.json()["choices"][0]["message"]["content"].strip(); break
            except Exception: time.sleep(2)
        else: cache[key] = None
        CF.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    out = cache[key]; flat = re.sub(r"[\s\.,!?]", "", out or "")
    return flat if out and sorted(flat) == sorted("".join(words)) else "".join(words)
def met(h, r):
    H = [tj(x) for x in h]; R = [tj(x) for x in r]; o = {}
    for n in (1, 2, 4): o[f"BLEU-{n}"] = round(sacrebleu.BLEU(max_ngram_order=n, tokenize="none").corpus_score(H, [R]).score, 2)
    o["chrF++"] = round(sacrebleu.corpus_chrf(["".join(x.split()) for x in H], [["".join(x.split()) for x in R]], word_order=2).score, 2)
    o["exact"] = round(float(np.mean([a.replace(" ", "") == b.replace(" ", "") for a, b in zip(H, R)])), 3); o["n"] = len(H); return o
out = {}
for part in sorted({r["part"] for r in rows}):
    P = [r for r in rows if r["part"] == part and r.get("gt")]
    if not P: continue
    allw = [str(r["top1_words"]).split() for r in P]
    refs = [r["gt"] for r in P]
    out[part] = dict(raw_order_all_words=met(["".join(w) for w in allw], refs), llm_reorder_all_words=met([reorder(w) for w in allw], refs),
                     product_gate0_8_text=met([r["text"] for r in P], refs))
    print(part, json.dumps(out[part], ensure_ascii=False), flush=True)
(ROOT / "artifacts/reports/metrics_ov3_slt_unseen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
