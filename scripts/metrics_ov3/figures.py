"""metrics-ov3 figures -> result_reporting/figures_ov3/*.png (reads artifacts/reports/metrics_ov3_*.json)"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ("C:/Windows/Fonts/leelawad.ttf", "C:/Windows/Fonts/tahoma.ttf"):
    try: fm.fontManager.addfont(f)
    except Exception: pass
plt.rcParams["font.family"] = ["Leelawadee UI", "Tahoma", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
OUT = ROOT / "result_reporting" / "figures_ov3"; OUT.mkdir(exist_ok=True, parents=True)
R = lambda n: json.loads((ROOT / "artifacts/reports" / n).read_text(encoding="utf-8"))
slr, sysr, unseen, perf = R("metrics_ov3_slr.json"), R("metrics_ov3_sys.json"), R("metrics_ov3_slt_unseen.json"), R("metrics_ov3_perf.json")
C1, C2, C3, GR = "#2b5cab", "#e0a800", "#c0392b", "#8a8f98"

def sty(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25)

# 1) isolated accuracy per dataset, Top-1 / Top-5 (all words) + 328-word daily subset
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [3, 2]})
names = ["TH_SL", "TTRS", "TSL-ONE-S", "ALL"]
x = range(len(names)); w = .36
ov = [slr["overall"][n] for n in names]
ax[0].bar([i - w / 2 for i in x], [m["top1"] * 100 for m in ov], w, color=C1, label="Top-1"); ax[0].bar([i + w / 2 for i in x], [m["top5"] * 100 for m in ov], w, color=C2, label="Top-5")
for i, m in enumerate(ov):
    ax[0].text(i - w / 2, m["top1"] * 100 + 1.5, f"{m['top1']*100:.0f}", ha="center", fontsize=8); ax[0].text(i + w / 2, m["top5"] * 100 + 1.5, f"{m['top5']*100:.0f}", ha="center", fontsize=8)
    ax[0].text(i, -14, f"n={m['n']}", ha="center", fontsize=7.5, color=GR)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels(names); ax[0].set_ylim(0, 108); ax[0].set_ylabel("%"); ax[0].set_title("คำเดี่ยว · ผู้ทำท่าที่ไม่เคยเห็น · ทุกคำ", fontsize=10); ax[0].legend(frameon=False, fontsize=8, loc="upper left"); sty(ax[0])
tn = ["Platinum", "Gold", "Silver"]; tm = [slr["tiers"][t]["ALL"] for t in tn]
ax[1].bar(range(3), [m["top1"] * 100 for m in tm], .5, color=[ "#6c7a89", "#e0a800", "#9aa5b1"])
for i, m in enumerate(tm):
    ax[1].text(i, m["top1"] * 100 + 1.5, f"{m['top1']*100:.0f}%", ha="center", fontsize=8); ax[1].text(i, -14, f"n={m['n']}\n{slr['tier_words'][tn[i]]} คำ", ha="center", fontsize=7.5, color=GR)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(tn); ax[1].set_ylim(0, 108); ax[1].set_title("Top-1 ตาม tier (328 คำ)", fontsize=10); sty(ax[1])
plt.tight_layout(); plt.savefig(OUT / "slr_isolated.png", dpi=170); plt.close()

# 2) SLT: raw order vs LLM re-order (BLEU-4 / chrF++)
t51 = sysr["sets"]["t51_test_x1.0"]["SLT"]; ub = unseen["tsl51_blind"]; rid = unseen["rid_blind"]
groups = [("TSL51 dev-test\n(ผู้ทำท่าคนเดิม, n=78)", t51["raw_order_all_words"], t51["llm_reorder_all_words"]), ("TSL51 ผู้ทำท่าใหม่\n(n=30)", ub["raw_order_all_words"], ub["llm_reorder_all_words"]), ("ประโยคธรรมชาติ RI\n(n=30)", rid["raw_order_all_words"], rid["llm_reorder_all_words"])]
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.3))
for k, key in enumerate(("BLEU-4", "chrF++")):
    for i, (n, raw, llm) in enumerate(groups):
        ax[k].bar(i - .19, raw[key], .36, color=GR, label="เรียงตามลำดับท่า (ดิบ)" if i == 0 else None); ax[k].bar(i + .19, llm[key], .36, color=C1, label="หลัง LLM เรียงคำใหม่" if i == 0 else None)
        ax[k].text(i - .19, raw[key] + 1, f"{raw[key]:.1f}", ha="center", fontsize=8); ax[k].text(i + .19, llm[key] + 1, f"{llm[key]:.1f}", ha="center", fontsize=8)
    ax[k].set_xticks(range(3)); ax[k].set_xticklabels([g[0] for g in groups], fontsize=8); ax[k].set_title(key, fontsize=10); ax[k].set_ylim(0, 100); sty(ax[k])
ax[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "slt_reorder.png", dpi=170); plt.close()

# 3) latency + throughput
fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.2))
L = perf["latency_ms"]; ax[0].barh(["p50", "p90", "p95"], [L["p50"], L["p90"], L["p95"]], color=[C1, C2, C3])
for i, v in enumerate([L["p50"], L["p90"], L["p95"]]): ax[0].text(v + 20, i, f"{v:,.0f} ms", va="center", fontsize=8)
ax[0].set_title(f"Sign service latency ต่อ utterance (n={perf['n']}, RTF {perf['RTF']['pooled']:.2f})", fontsize=9.5); ax[0].invert_yaxis(); ax[0].set_xlim(0, max(L["p95"] * 1.25, 1)); sty(ax[0])
c = perf["concurrency_in_process"]; ks = sorted(c, key=int)
ax[1].bar([f"{k} ผู้ใช้" for k in ks], [c[k]["throughput_req_s"] for k in ks], .5, color=C1)
for i, k in enumerate(ks): ax[1].text(i, c[k]["throughput_req_s"] + .02, f"{c[k]['throughput_req_s']:.2f} req/s", ha="center", fontsize=8)
ax[1].set_title("Throughput (replay ในเครื่อง, CPU)", fontsize=9.5); sty(ax[1])
plt.tight_layout(); plt.savefig(OUT / "perf.png", dpi=170); plt.close()
print("figures ->", OUT)
