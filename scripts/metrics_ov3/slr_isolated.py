"""metrics-ov3 · SLR isolated accuracy of the v12 reader (encoder = models/model-v12/encoder.pt).

Protocol = the project's held-out-SIGNER retrieval protocol (scripts/train_encoder.py::protocols): queries are `test`-role clips
(signers never in the bank), the bank is the train-only bank (artifacts/eval/bank_eval.npz, built with the same encoder), score =
mean of the top-2 instance similarities per concept. Top-1/Top-5 over words that have >=1 bank example.
  Track 1 = queries whose word is in the 328-word daily vocabulary, candidates = those 328 words (closed set)
  Track 2 = queries whose word is NOT in the 328 (Bronze), candidates = the whole open vocabulary
Output: artifacts/reports/metrics_ov3_slr.json
"""
import sys, json, os, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, torch
import train_encoder as te
from modules.encoder import load_encoder, embed_parts, prep, concept_scores
from modules.parts import to_iso

store_dir = te.MM; te.ensure_mm()
store = te.PoseStoreMM()
clips, iso, concepts, cidx, daily = te.load_tables(store)
ev = iso.reset_index(drop=True)
NULL = te.NULL
bank = np.load(ROOT / "artifacts/eval/bank_eval.npz")
bank_clip = {c: i for i, c in enumerate(bank["clip"].astype(str))}
tr = ((ev.role == "train") & (ev.concept != NULL) & ev.clip_id.isin(bank_clip)).values
Zb = bank["Z"][[bank_clip[c] for c in ev.clip_id[tr]]].astype(np.float32)
Zb /= np.linalg.norm(Zb, axis=1, keepdims=True) + 1e-9
cb = ev.c.values[tr]
print("bank", Zb.shape, "concepts", len(set(cb)), flush=True)

dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = load_encoder(ROOT / "models/model-v12", ROOT / "models/model-v12/encoder.pt", device=dev)

def embed(rows):
    out = []
    B = 256
    for i in range(0, len(rows), B):
        parts = []
        for r in rows.iloc[i:i + B].itertuples():
            kp, sc, hw = store.get(int(r.row), int(r.f0), int(r.f1))
            parts.append(prep(to_iso(kp, hw), sc))
        out.append(embed_parts(enc, parts, bs=32, device=dev))
        print("embedded", min(i + B, len(rows)), "/", len(rows), flush=True)
    Z = np.concatenate(out); return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

# sanity: the encoder re-embeds 120 bank clips to the stored vectors (same encoder as the bank)
chk = ev[tr].sample(120, random_state=0)
Zc = embed(chk); ref = bank["Z"][[bank_clip[c] for c in chk.clip_id]].astype(np.float32)
ref /= np.linalg.norm(ref, axis=1, keepdims=True)
cos = (Zc * ref).sum(1); print("bank-vs-reembed cos min/mean", cos.min(), cos.mean(), flush=True)

q = ((ev.role.isin(["val", "test"])) & (ev.concept != NULL) & ev.dataset.isin(["th_sl", "ttrs", "tslone"])).values
qe = ev[q].reset_index(drop=True)
t0 = time.time(); Zq = embed(qe); print("query embed %.0fs" % (time.time() - t0), flush=True)
np.save(ROOT / "cache/ov3_slr_query_emb.npy", Zq.astype(np.float16)); qe.to_parquet(ROOT / "cache/ov3_slr_query_index.parquet")

C = len(concepts)
S = concept_scores(Zq, Zb, cb, C); S[:, cidx[NULL]] = -2
import csv
from modules.utils import read_json
cmap = read_json(ROOT / "cloud_s3/data_prep/manifest/concepts.json")["concept"]
mat = list(csv.DictReader(open(ROOT / "result_reporting/data_coverage_matrix_v12.csv", encoding="utf-8-sig")))
sig = {}
for r in mat:
    c = cmap.get(r["word"], r["word"])
    sig[c] = max(sig.get(c, 0), int(r["signers_after"]))
daily_cols = np.array(sorted(cidx[c] for c in sig if c in cidx))
print("328 words ->", len(sig), "concepts,", len(daily_cols), "in the eval vocabulary", flush=True)
depth = {cidx[c]: n for c, n in sig.items() if c in cidx}
def tier(c):
    d = depth.get(c, 0)
    return "Platinum" if d >= 10 else "Gold" if d >= 5 else "Silver"
tq = qe.c.values
in_bank = np.isin(tq, cb)
is_daily = np.isin(tq, daily_cols)

def metr(mask, allowed=None):
    s = S[mask].copy(); t = tq[mask]
    if allowed is not None:
        m = np.full(s.shape[1], True); m[allowed] = False; s[:, m] = -9
    ok = np.isin(t, cb) & (s[np.arange(len(s)), t] > -1.5) if len(t) else np.array([], bool)
    s, t = s[ok], t[ok]
    if len(t) == 0: return dict(n=0)
    rank = (s > s[np.arange(len(t)), t][:, None]).sum(1)
    r1 = rank < 1; r5 = rank < 5
    rng = np.random.RandomState(0)
    bs = [(r1[i].mean(), r5[i].mean()) for i in (rng.randint(0, len(t), len(t)) for _ in range(1000))]
    lo = np.percentile(bs, 2.5, axis=0); hi = np.percentile(bs, 97.5, axis=0)
    return dict(n=int(len(t)), top1=float(r1.mean()), top5=float(r5.mean()), top1_ci=[float(lo[0]), float(hi[0])], top5_ci=[float(lo[1]), float(hi[1])],
                words=int(len(set(t))), signers=int(qe.signer[mask].nunique()))

res = {"bank_clips": int(tr.sum()), "bank_vs_reembed_cos_min": float(cos.min()), "daily_words": int(len(daily_cols))}
dsets = {"TH_SL": "th_sl", "TTRS": "ttrs", "TSL-ONE-S": "tslone"}
res["track1"] = {}; res["track2"] = {}; res["tiers"] = {}; res["overall"] = {}
for name, ds in dsets.items():
    d = (qe.dataset == ds).values
    res["track1"][name] = metr(d & is_daily, allowed=daily_cols)
    res["track2"][name] = metr(d & ~is_daily)
    res["overall"][name] = metr(d)
    for tn in ("Platinum", "Gold", "Silver"):
        tm = np.array([tier(c) == tn for c in tq]) & is_daily
        res["tiers"].setdefault(tn, {})[name] = metr(d & tm, allowed=daily_cols)
for tn in ("Platinum", "Gold", "Silver"):
    tm = np.array([tier(c) == tn for c in tq]) & is_daily
    res["tiers"][tn]["ALL"] = metr(tm, allowed=daily_cols)
res["track1_test_only"] = {}
for name, ds in dsets.items():
    res["track1_test_only"][name] = metr((qe.dataset == ds).values & (qe.role == "test").values & is_daily, allowed=daily_cols)
    res["overall_test_only"] = res.get("overall_test_only", {}); res["overall_test_only"][name] = metr((qe.dataset == ds).values & (qe.role == "test").values)
d3 = qe.dataset.isin(list(dsets.values())).values
res["track1"]["ALL"] = metr(d3 & is_daily, allowed=daily_cols)
res["track2"]["ALL"] = metr(d3 & ~is_daily)
res["overall"]["ALL"] = metr(d3)
res["tier_words"] = {tn: int(sum(1 for c in daily_cols if tier(c) == tn)) for tn in ("Platinum", "Gold", "Silver")}
res["tier_rule"] = "signers per word in the v12 bank (data_coverage_matrix_v12.signers_after): Platinum >=10, Gold 5-9, Silver <=4"
res["n_concepts_328"] = len(sig)
json.dump(res, open(ROOT / "artifacts/reports/metrics_ov3_slr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
