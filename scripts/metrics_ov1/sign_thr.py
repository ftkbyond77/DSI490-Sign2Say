"""metrics-ov1 (2) · sign recognition at three display thresholds on the calibrated P(correct) of every decoded segment:
   none (no threshold: every decoded segment's top-1 word is shown) · 0.5 · 0.8   (+ 0.874 = the product's acceptance threshold, for reference)
Per set: shown-word WER (utterance mean, same definition as displayed_WER), precision of shown words, share of segments shown,
correct-shown / reference words (coverage), wrong-shown per utterance, BLEU-4 / chrF++ of the shown-word string vs the TSL51 template sentence.
Nothing is tuned; the segments come from the unchanged v12 chain (diag_v12 capture).
  python scripts/metrics_ov1/sign_thr.py -> cache/ov1/sign_thr.json"""
import json, sys, types
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.append(str(ROOT / "cache" / "side_pkgs"))
sys.stdout.reconfigure(encoding="utf-8")
import diag_v12, diag_v11
from modules.decode import wer
from modules.utils import PREP, read_json

THR = [("none", None), ("0.5", 0.5), ("0.8", 0.8), ("0.874", 0.874)]


def tok(s):
    from pythainlp.tokenize import word_tokenize
    return " ".join(t for t in word_tokenize(str(s), engine="newmm", keep_whitespace=False) if t.strip())


def compute(name, rows, segs_all, sc_all):
    ref_map = read_json(PREP / "params" / "tsl51_thai_sentences.json") if name.startswith(("t51", "w_t51")) else None
    out = {}
    import sacrebleu
    for tn, t in THR:
        werl, nshow = [], 0; nseg = 0; ok_shown = 0; n_ref = 0; wrong = 0; hyps, refs = [], []
        for r, segs, x in zip(rows, segs_all, sc_all):
            live = [s for s in segs if s["status"] != "transition"]
            shown, oks = [], []
            for s, ok in zip(live, x["correct"]):
                nseg += 1
                if t is None or (s.get("p_correct") or 0) >= t:
                    shown.append(s["nearest"]); oks.append(bool(ok))
            werl.append(wer(r["ref"], shown) if r["ref"] else float(len(shown) > 0))
            nshow += len(shown); ok_shown += sum(oks); wrong += len(oks) - sum(oks); n_ref += len(r["ref"])
            if ref_map is not None:
                ref = ref_map.get(" ".join(sorted(r["ref"]))) or ref_map.get(" ".join(r["ref"]))
                if ref:
                    hyps.append(tok("".join(shown))); refs.append(tok(ref))
        m = dict(n=len(rows), WER=float(np.mean(werl)), precision=ok_shown / nshow if nshow else None, share_shown=nshow / max(nseg, 1),
                 coverage=ok_shown / max(n_ref, 1), wrong_per_utt=wrong / max(len(rows), 1), shown_per_utt=nshow / max(len(rows), 1))
        if hyps:
            m["BLEU4"] = float(sacrebleu.corpus_bleu(hyps, [refs], tokenize="none").score)
            m["chrF"] = float(sacrebleu.corpus_chrf(["".join(h.split()) for h in hyps], [["".join(r.split()) for r in refs]], word_order=2).score)
        out[tn] = m
    return out


def main():
    res = {}
    for grp in ("tune", "devtest"):
        diag_v12._BLOCKS.clear(); diag_v12._ROWS.clear()
        a = types.SimpleNamespace(step="v12", tag="v12", sets=grp, out=f"metrics_ov1_thr_{grp}", cand="", freeze=False, vocab="conversation")
        sys.argv = ["diagnose.py", "v12", "--tag", "v12", "--sets", grp, "--out", f"metrics_ov1_thr_{grp}"]
        import diagnose
        diagnose.main()
        for n, blk in diag_v12._BLOCKS.items():
            if n.startswith(("idle", "w_idle", "tail", "w_tail")):
                continue
            res[f"{grp}:{n}"] = compute(n, diag_v12._ROWS[n], blk[5], blk[6])
        (ROOT / "cache" / "ov1" / "sign_thr.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("done", grp, flush=True)


if __name__ == "__main__":
    main()
