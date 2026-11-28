"""Normal = larger of the 14-day and 56-day medians? Added after a false alert when Fox-Delma re-opened after a
two-week closure (June 2017): the 14-day normal had dropped to the closed level. Checked on 2016 validation first."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from cem import core
VAL, TEST = slice("2016-09-01", "2016-12-31 23:00"), slice("2017-03-01", "2017-12-31 23:00")
for site, seed in [("Fox", 7), ("Wolf", 11)]:
    raw, temp = core.load_site(site); df, *_ = core.clean(raw); rng = np.random.default_rng(seed)
    a, l1 = core.inject_faults(df, "2016-07-01", "2016-08-31 23:00", 10, rng)
    b, l2 = core.inject_faults(a, "2016-09-01", "2016-12-31 23:00", 20, rng)
    inj, l3 = core.inject_faults(b, "2017-03-01", "2017-12-31 23:00", 20, rng); lab = l1 + l2 + l3
    n14 = core.rolling_normal(inj, "14D"); n56 = core.rolling_normal(inj, "56D")
    for name, nor in [("14-day", n14), ("max(14, 56-day)", np.maximum(n14, n56.fillna(n14)))]:
        sc = nor.rolling(24 * 28, min_periods=24).mean()
        fl, _ = core.flag_rule(inj / nor, extra=inj - nor, scale=sc)
        for per, pl in [(VAL, "2016 val"), (TEST, "2017 test")]:
            f, l = fl.loc[per], lab.loc[per]
            al = tp = 0; c = t = 0
            for col in f.columns:
                for s, e in core.events(f[col], gap=24): al += 1; tp += bool(l[col].loc[s:e].any())
                ev = core.events(l[col] == 1, gap=1); t += len(ev); c += sum(bool(f[col].loc[s:e].any()) for s, e in ev)
            print(site, pl, name, "F1", round(f1_score(l.values.ravel(), f.values.ravel()), 3), "alerts right", round(tp / al, 3), al, "caught", c, t)
        if site == "Fox":
            big = (inj / nor).loc["2017-06-20":"2017-07-10", "Delma"].max()
            print("   Delma max ratio after June closure:", round(big, 1))
