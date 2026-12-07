"""python mos_score.py mos_L01.csv mos_L02.csv ...  -> MOS (mean, 95% CI over listeners x clips) per voice, using answer_key.json"""
import sys, json, csv, math
from pathlib import Path
key = json.load(open(Path(__file__).with_name("answer_key.json"), encoding="utf-8"))
sc = {"male": [], "female": []}; per = {}
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f, encoding="utf-8")):
        sc[key[r["clip"]]["voice"]].append(int(r["score"])); per.setdefault(r["listener"], []).append(int(r["score"]))
allv = sc["male"] + sc["female"]
def ms(v):
    n = len(v); m = sum(v) / n; sd = (sum((x - m) ** 2 for x in v) / max(n - 1, 1)) ** .5
    return f"MOS {m:.2f} +/- {1.96 * sd / math.sqrt(n):.2f} (n={n})"
for k, v in sc.items(): print(k, ms(v) if v else "-")
print("all", ms(allv)); print("listeners", len(per))
