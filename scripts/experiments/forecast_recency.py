"""Does giving recent data more weight help? Choice made on 2016 (walk-forward Sep-Dec 2016)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from cem import core
out = {}
for site in ["Fox", "Wolf"]:
    raw, temp = core.load_site(site); df, *_ = core.clean(raw); c = core.SITE_HOLIDAYS[site]
    for b in df.columns:
        for hl in [None, 60, 120]:
            parts = []
            for ms in pd.date_range("2016-09-01", "2016-12-01", freq="MS"):
                m = core.fit_forecaster(df[b], temp, c, end=ms - pd.Timedelta(hours=1), half_life_days=hl)
                parts.append(core.predict(m, df[b], temp, c, start=ms, end=ms + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)))
            out[f"{site}/{b}/{hl}"] = core.forecast_metrics(pd.concat(parts))
r = pd.DataFrame(out).T
r["hl"] = [i.split("/")[2] for i in r.index]
print(r.groupby("hl")[["mape", "cvrmse", "coverage80"]].mean().round(2))
print(r.round(2).to_string())
json.dump(out, open(os.path.join(core.DATA, "forecast_recency_2016.json"), "w"), indent=1)
