"""Choose the minimum extra kWh for a fault alert on Fox Sep-Dec 2016 (2017 rows are printed only to report)."""
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
from cem import core
from sklearn.metrics import f1_score, precision_score, recall_score
def run(site, seed, per):
    raw,temp=core.load_site(site); df,*_=core.clean(raw); rng=np.random.default_rng(seed)
    a,l1=core.inject_faults(df,"2016-07-01","2016-08-31 23:00",10,rng); b,l2=core.inject_faults(a,"2016-09-01","2016-12-31 23:00",20,rng)
    inj,l3=core.inject_faults(b,"2017-03-01","2017-12-31 23:00",20,rng); lab=l1+l2+l3
    normal=core.rolling_normal(inj); ratio=inj/normal; scale=normal.rolling(24*28,min_periods=24).mean()
    for m in [0,0.05,0.1,0.15,0.2,0.3]:
        fl,_=core.flag_rule(ratio)
        fl=fl & ((inj-normal) >= m*scale).fillna(False)
        f=fl.loc[per]; l=lab.loc[per]; y=l.values.ravel(); p=f.values.ravel()
        al=tp=0; caught=tot=0
        for c in f.columns:
            for s,e in core.events(f[c],gap=24): al+=1; tp+=bool(l[c].loc[s:e].any())
            ev=core.events(l[c]==1,gap=1); tot+=len(ev); caught+=sum(bool(f[c].loc[s:e].any()) for s,e in ev)
        print(site, per.start[:4], m, "F1",round(f1_score(y,p),3),"P",round(precision_score(y,p),3),"alertP",round(tp/al,3),al,"caught",caught,tot)
VAL=slice("2016-09-01","2016-12-31 23:00"); TEST=slice("2017-03-01","2017-12-31 23:00")
run("Fox",7,VAL); run("Fox",7,TEST); run("Wolf",11,TEST)
