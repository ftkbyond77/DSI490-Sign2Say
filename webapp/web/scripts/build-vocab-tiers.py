"""Build public/data/vocab-tiers.json — the vocabulary tiers shown in the first-visit tutorial (Section 2).

Dev tool only (the web image does not ship the model files): run from the repo root after a model change, commit the JSON.
    python webapp/web/scripts/build-vocab-tiers.py [models/model-v12]

Tiers come from what the shipped model actually holds, nothing is guessed:
  * daily words (vocab_conversation.json, the 328 "ประจำวัน" concepts):
      rel   = class_prior.npz "rel"  — leave-one-signer-out top-1 accuracy of the word inside the bank (smoothed)
      depth = class_prior.npz "depth" — distinct signers of the word in the bank
      platinum: depth >= 4 and rel >= 0.90 | gold: depth >= 2 and rel >= 0.85 | silver: the rest
  * every other concept of the bank (bronze): the sub-level is the data depth: high = >= 3 signers, medium = 2 signers,
    low = 1 signer. Their accuracy is measured here over the WHOLE bank (every word competes, as when the user picks the
    "all words" vocabulary), with the runtime's top-2-mean rule and word variants folded under the bare word:
      loso = leave-one-signer-out top-1 (words with >= 2 signers: is the word recognised from a person it has not seen?)
      loco = leave-one-clip-out top-1, same signer allowed (1-signer words with >= 2 clips: an optimistic upper bound,
             there is no second person to test on); 1-signer words with one clip cannot be measured at all (null).
Variants of one word ("คำ (แหล่งที่มา)") are merged under the bare word, keeping the best numbers.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MD = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "model-v12"
OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "vocab-tiers.json"


def bare(w: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", w).strip()


def bank_accuracy(bank, fold):
    """Per clip: (loso hit or -1 if no other signer has the word, loco hit or -1 if the word has no other clip)."""
    Z = bank["Z"].astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
    c = fold[bank["c"].astype(np.int64)]
    sg = np.unique(np.asarray(bank["signer"]), return_inverse=True)[1]
    o = np.argsort(c, kind="stable")
    Z, c, sg = Z[o], c[o], sg[o]
    present, starts = np.unique(c, return_index=True)
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(c)]))
    n = len(c)
    loso, loco = np.full(n, -1, np.int8), np.full(n, -1, np.int8)

    def best(S):
        t1 = np.maximum.reduceat(S, starts, axis=1)
        S2 = np.where(S >= t1[:, seg] - 1e-7, -2.0, S)
        t2 = np.maximum.reduceat(S2, starts, axis=1)
        top = np.where(t2 > -1.5, (t1 + t2) / 2, t1)
        return present[top.argmax(1)], t1.max(1)

    rows = np.arange(n)
    for a in range(0, n, 512):
        b = min(n, a + 512)
        S = Z[a:b] @ Z.T
        S[np.arange(b - a), rows[a:b]] = -2.0                    # never match a clip with itself
        own = c[None, :] == c[a:b, None]
        has_clip = (own & (S > -1.5)).any(1)
        pred, _ = best(S)
        loco[a:b] = np.where(has_clip, pred == c[a:b], -1)
        S[sg[a:b, None] == sg[None, :]] = -2.0                   # hide everything by the same person
        has_other = (own & (S > -1.5)).any(1)
        pred, _ = best(S)
        loso[a:b] = np.where(has_other, pred == c[a:b], -1)
    inv = np.empty(n, np.int64)
    inv[o] = np.arange(n)
    return loso[inv], loco[inv]


def main():
    concepts = json.loads((MD / "concepts.json").read_text(encoding="utf-8"))
    conv = set(json.loads((MD / "vocab_conversation.json").read_text(encoding="utf-8"))["concepts"])
    prior = np.load(MD / "class_prior.npz")
    rel, depth = prior["rel"], prior["depth"]
    bank = np.load(MD / "bank.npz", allow_pickle=True)
    names = [bare(w) for w in concepts]
    ids = {w: i for i, w in reversed(list(enumerate(names)))}
    fold = np.array([ids[w] for w in names], np.int64)
    loso, loco = bank_accuracy(bank, fold)
    hits = collections.defaultdict(lambda: [[], []])           # bare word -> [loso hits, loco hits]
    for ci, h1, h2 in zip(bank["c"].tolist(), loso.tolist(), loco.tolist()):
        if h1 >= 0: hits[names[ci]][0].append(h1)
        if h2 >= 0: hits[names[ci]][1].append(h2)
    signers, clips = collections.defaultdict(set), collections.Counter()
    for c, s in zip(bank["c"].tolist(), bank["signer"].tolist()):
        signers[c].add(s)
        clips[c] += 1

    daily, other = {}, {}
    for i, w in enumerate(concepts):
        if w in conv:
            r, d = float(rel[i]), int(depth[i])
            tier = "platinum" if d >= 4 and r >= 0.90 else "gold" if d >= 2 and r >= 0.85 else "silver"
            daily[w] = (w, tier, round(r, 3), d, clips[i])
            continue
        if i not in clips:
            continue
        b = bare(w)
        # the null class, single letters / marks and the alphabet signs (A-Z, ก-ฮ, สระอ…, ไม้เอก…): fingerspelling has its own mode, they are not words
        if not b or b.startswith("<") or re.fullmatch(r"\w|[^\w\s]|สระ[เแโใไ]?อ\S{0,3}|วรรณยุกต์\S*|ไม้(?:เอก|โท|ตรี|จัตวา|ไต่คู้|ยมก|หันอากาศ|มลาย|ม้วน|ทัณฑฆาต)", b):
            continue
        s = len(signers[i])
        prev = other.get(b)
        if prev is None or s > prev[1]:
            other[b] = (b, s, clips[i] + (prev[2] if prev else 0))
        else:
            other[b] = (b, prev[1], prev[2] + clips[i])
    for b in [k for k in other if k in daily]:      # a daily word's other variants stay with the daily word
        del other[b]

    rank = {"platinum": 0, "gold": 1, "silver": 2}
    d_rows = sorted(daily.values(), key=lambda x: (rank[x[1]], -x[2], -x[3], x[0]))
    o_rows = sorted(other.values(), key=lambda x: (-x[1], -x[2], x[0]))
    lvl = lambda s: "high" if s >= 3 else "medium" if s == 2 else "low"   # noqa: E731

    def acc(w, s):
        a, b = hits[w]
        if s >= 2 and a: return round(float(np.mean(a)), 3), "loso"
        if b: return round(float(np.mean(b)), 3), "loco"
        return None, None

    b_rows = [[w, lvl(s), s, n, *acc(w, s)] for w, s, n in o_rows]
    summary = {}
    for L in ("high", "medium", "low"):
        rs = [r for r in b_rows if r[1] == L]
        m = [r for r in rs if r[4] is not None]
        summary[L] = {"words": len(rs), "measured": len(m), "method": "loso" if L != "low" else "loco",
                      "acc": round(float(np.mean([r[4] for r in m])), 3) if m else None,
                      "signers": round(float(np.mean([r[2] for r in rs])), 2), "clips": round(float(np.mean([r[3] for r in rs])), 2)}
    out = {
        "_doc": "Generated by webapp/web/scripts/build-vocab-tiers.py from the shipped model; do not edit by hand.",
        "model": MD.name,
        "rules": {"platinum": "signers>=4 & loso_acc>=0.90", "gold": "signers>=2 & loso_acc>=0.85", "silver": "other daily words",
                  "bronze": {"high": "signers>=3", "medium": "signers==2", "low": "signers==1"}},
        # daily: [word, tier, leave-one-signer-out accuracy, signers, clips]
        "daily": [list(r) for r in d_rows],
        # bronze: [word, level, signers, clips, accuracy or null, "loso" | "loco" | null]  (see the module docstring)
        "bronze": b_rows,
        # per level: words, words with a measurable accuracy, mean accuracy, mean signers / clips per word
        "bronze_summary": summary,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    c1 = collections.Counter(r[1] for r in d_rows)
    c2 = collections.Counter(lvl(r[1]) for r in o_rows)
    print(json.dumps(summary, ensure_ascii=False))
    print(f"{OUT} · daily {len(d_rows)} {dict(c1)} · bronze {len(o_rows)} {dict(c2)} · {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
