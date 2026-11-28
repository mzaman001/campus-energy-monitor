"""Compare fault-detection variants. Tuning only on Fox 2016 (Sep-Dec); test on 2017 (Fox and Wolf)."""
import sys, os, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import f1_score, precision_score, recall_score
from cem import core

def prep(site, seed):
    raw, temp = core.load_site(site); df, *_ = core.clean(raw)
    rng = np.random.default_rng(seed)
    a, l1 = core.inject_faults(df, "2016-07-01", "2016-08-31 23:00", 10, rng)
    b, l2 = core.inject_faults(a, "2016-09-01", "2016-12-31 23:00", 20, rng)
    c, l3 = core.inject_faults(b, "2017-03-01", "2017-12-31 23:00", 20, rng)
    _, ratio, _ = core.fault_flags(c)
    return ratio, l1 + l2 + l3, temp

def feats(ratio, temp, b, k):
    r = ratio[b]; others = ratio.drop(columns=b)
    f = core.clf_features(r, temp)
    f["site_med"] = others.median(axis=1)               # how the rest of campus behaves this hour
    f["site_share"] = (others > k).mean(axis=1)
    f["rel"] = r / f.site_med
    return f

def ev_prec(flags, lab):
    tp = n = 0
    for b in flags.columns:
        for s, e in core.events(flags[b], gap=2):
            n += 1; tp += bool(lab[b].loc[s:e].any())
    return tp / n if n else np.nan, n

def score(flags, lab, per):
    f = flags.loc[per]; l = lab.loc[per]; y = l.values.ravel(); p = f.values.ravel().astype(int)
    ep, n = ev_prec(f, l)
    caught = sum(bool(f[b].loc[s:e].any()) for b in f.columns for s, e in core.events(l[b] == 1, gap=1))
    tot = sum(len(core.events(l[b] == 1, gap=1)) for b in f.columns)
    return dict(P=round(precision_score(y, p), 3), R=round(recall_score(y, p), 3), F1=round(f1_score(y, p), 3),
                event_precision=round(ep, 3), alerts=n, caught=f"{caught}/{tot}")

K = core.RULE_K
def rule(ratio, k=K): return (ratio > k).fillna(False)
def campus_supp(ratio, flags, k=K, share=0.5):
    s = (ratio > k).mean(axis=1) >= share
    return flags & ~np.repeat(s.values[:, None], flags.shape[1], axis=1)
def persist(ratio, k, k2):
    hi = ratio > k
    two = hi & (hi.shift(1, fill_value=False) | hi.shift(-1, fill_value=False))
    return (two | (ratio > k2)).fillna(False)

VAL, TEST = slice("2016-09-01", "2016-12-31 23:00"), slice("2017-03-01", "2017-12-31 23:00")
fox = prep("Fox", 7); wolf = prep("Wolf", 11)

# tune persistence on Fox validation
best = None
for k, k2 in itertools.product([1.2, 1.25, 1.3, 1.35, 1.4], [1.5, 1.6, 1.8, 2.0, 9]):
    fl = campus_supp(fox[0], persist(fox[0], k, k2), k)
    s = score(fl, fox[1], VAL)
    if best is None or s["F1"] > best[0]["F1"]: best = (s, k, k2)
print("best persistence on VAL", best)
_, kP, k2P = best

# classifier with campus features: train Jul-Aug 2016 Fox, tune prob threshold on VAL
def Xy(d, per, k=K):
    ratio, lab, temp = d
    X = pd.concat([feats(ratio, temp, b, k).loc[per] for b in ratio.columns]); y = pd.concat([lab[b].loc[per] for b in ratio.columns])
    return X, y
Xtr, ytr = Xy(fox, slice("2016-07-01", "2016-08-31 23:00"))
clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0).fit(Xtr, ytr)
def prob(d):
    ratio, lab, temp = d
    return pd.DataFrame({b: clf.predict_proba(feats(ratio, temp, b, K))[:, 1] for b in ratio.columns}, index=ratio.index)
pf, pw = prob(fox), prob(wolf)
bt = max(((t, score(pf > t, fox[1], VAL)["F1"]) for t in np.arange(0.2, 0.9, 0.05)), key=lambda x: x[1])[0]
print("best prob threshold on VAL", round(bt, 2))

out = {}
for name, d, p in [("Fox", fox, pf), ("Wolf", wolf, pw)]:
    ratio, lab, _ = d
    out[name] = {
        "A rule 1.30": score(rule(ratio), lab, TEST),
        "B rule + campus-wide filter": score(campus_supp(ratio, rule(ratio)), lab, TEST),
        f"C B + 2h persistence (k={kP}, spike {k2P})": score(campus_supp(ratio, persist(ratio, kP, k2P), kP), lab, TEST),
        f"D XGBoost + campus features (p>{bt:.2f})": score(p > bt, lab, TEST),
        "E rule AND XGBoost": score(rule(ratio) & (p > bt), lab, TEST),
    }
for s, v in out.items():
    print(s); print(pd.DataFrame(v).T.to_string())
json.dump(dict(results=out, persistence=dict(k=kP, k2=k2P), prob_threshold=round(float(bt), 2)),
          open(os.path.join(core.DATA, "fault_methods.json"), "w"), indent=1)
