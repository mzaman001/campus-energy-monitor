"""Night/day ratio of every usable 'College Classroom' building in BDG2 (2016) -> data/classroom_benchmark.json.
Usage: python scripts/experiments/classroom_benchmark.py path/to/bdg2_folder"""
import sys, os, json
import pandas as pd
SRC = sys.argv[1] if len(sys.argv) > 1 else "bdg2"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "classroom_benchmark.json")
m = pd.read_csv(os.path.join(SRC, "metadata.csv"))
ids = m[(m.sub_primaryspaceusage == "College Classroom") & m.electricity.notna()].building_id.tolist()
e = pd.read_csv(os.path.join(SRC, "electricity.csv"), usecols=["timestamp"] + ids, parse_dates=["timestamp"], index_col=0).loc["2016"]
i = e.index
day = (i.hour >= 9) & (i.hour < 17) & (i.dayofweek < 5)
night = (i.hour >= 22) | (i.hour < 6)
rows = []
for b in e.columns:
    s = e[b]
    # same quality rules as the app: skip meters with >20% missing, >5% zeros, >20% stuck hours
    if s.isna().mean() > 0.2 or (s == 0).mean() > 0.05 or s.mean() <= 0 or (s.diff() == 0).mean() > 0.2:
        continue
    rows.append(dict(building=b, site=b.split("_")[0], ratio=s[night].mean() / s[day].mean()))
r = pd.DataFrame(rows)
json.dump(dict(n=len(r), sites=int(r.site.nunique()), median=float(r.ratio.median()), p75=float(r.ratio.quantile(.75)),
               p90=float(r.ratio.quantile(.9)), ratios=r.ratio.round(4).tolist(), buildings=r.building.tolist()), open(OUT, "w"))
print(len(r), "buildings,", r.site.nunique(), "campuses; median", round(r.ratio.median(), 3), "p90", round(r.ratio.quantile(.9), 3))
