"""Choose between the raw and the level-scaled forecaster using 2016 only (walk-forward Sep-Dec 2016)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from cem import core
out = {}
for site in ["Fox", "Wolf"]:
    raw, temp = core.load_site(site); df, *_ = core.clean(raw); c = core.SITE_HOLIDAYS[site]
    for b in df.columns:
        for mode in ["raw", "scaled"]:
            parts = []
            for ms in pd.date_range("2016-09-01", "2016-12-01", freq="MS"):
                m = core.fit_forecaster(df[b], temp, c, end=ms - pd.Timedelta(hours=1), mode=mode)
                parts.append(core.predict(m, df[b], temp, c, start=ms, end=ms + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)))
            out[f"{site}/{b}/{mode}"] = core.forecast_metrics(pd.concat(parts))
r = pd.DataFrame(out).T
r.index = pd.MultiIndex.from_tuples([tuple(i.split("/")) for i in r.index])
print(r.round(2).to_string())
print(r.groupby(level=2).mean().round(2))
json.dump({k: v for k, v in out.items()}, open(os.path.join(core.DATA, "forecast_modes_2016.json"), "w"), indent=1)
