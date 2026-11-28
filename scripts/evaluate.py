"""Validation on unseen data: Fox 2017 (new year) and Wolf (new campus, Ireland).
All choices (thresholds, normal window, forecast mode) were made on 2016 data only.
Writes data/validation.json.  Takes about 10 minutes."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from cem import core

TRAIN_CLF = slice("2016-07-01", "2016-08-31 23:00")   # labelled faults to train the classifier
VAL = slice("2016-09-01", "2016-12-31 23:00")         # to choose the classifier threshold
TEST = slice("2017-03-01", "2017-12-31 23:00")        # never used for any choice
WEEKS = (pd.Timestamp("2017-12-31") - pd.Timestamp("2017-03-01")).days / 7


def old_rule(df):
    """The rule from the first review: every hour above 1.30 x the 28-day normal."""
    r = df / core.rolling_normal(df, "28D")
    return (r > 1.30).fillna(False)


def clf_feats(ratio, temp, b):
    others = ratio.drop(columns=b)
    f = core.clf_features(ratio[b], temp)
    f["site_med"] = others.median(axis=1)
    f["site_share"] = (others > core.RULE_K).mean(axis=1)
    f["rel"] = ratio[b] / f.site_med
    return f


def scores(flags, lab, score=None, per=TEST):
    f, l = flags.loc[per].astype(bool), lab.loc[per]
    y, p = l.values.ravel(), f.values.ravel().astype(int)
    alerts = tp = caught = total = 0
    for b in f.columns:
        for s, e in core.events(f[b], gap=24):          # alerts less than a day apart are one alert (as in the app)
            alerts += 1; tp += bool(l[b].loc[s:e].any())
        ev = core.events(l[b] == 1, gap=1)
        total += len(ev); caught += sum(bool(f[b].loc[s:e].any()) for s, e in ev)
    out = dict(precision=round(precision_score(y, p), 3), recall=round(recall_score(y, p), 3), f1=round(f1_score(y, p), 3),
               alerts=alerts, alert_precision=round(tp / alerts, 3) if alerts else None,
               alerts_per_building_week=round(alerts / f.shape[1] / WEEKS, 2),
               faults_caught=caught, faults_total=total, fault_recall=round(caught / total, 3))
    if score is not None:
        s = score.loc[per].values.ravel(); ok = ~np.isnan(s)
        out["auc"] = round(roc_auc_score(y[ok], s[ok]), 3)
    return out


R = {}
clf_fox = thr_fox = None
for site, seed in [("Fox", 7), ("Wolf", 11)]:
    t0 = time.time()
    raw, temp = core.load_site(site)
    df, rej, log, dip = core.clean(raw)
    country = core.SITE_HOLIDAYS[site]
    S = R[site] = dict(rejected=rej, buildings=list(df.columns))

    # ---------------- forecasting: retrain at the start of each 2017 month on everything before it
    fc = {}
    for b in df.columns:
        res = {}
        for mode in ["scaled", "raw"]:
            parts = []
            for ms in pd.date_range("2017-01-01", "2017-12-01", freq="MS"):
                m = core.fit_forecaster(df[b], temp, country, end=ms - pd.Timedelta(hours=1), mode=mode)
                parts.append(core.predict(m, df[b], temp, country, start=ms, end=ms + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)))
            res[mode] = core.forecast_metrics(pd.concat(parts), naive=df[b].shift(168).loc[pd.concat(parts).index])
        met = res["scaled"]
        met["raw_model_cvrmse"] = res["raw"]["cvrmse"]; met["raw_model_mape"] = res["raw"]["mape"]
        fc[b] = {k: round(v, 2) for k, v in met.items()}
    S["forecast"] = fc
    S["forecast_mean"] = {k: round(float(np.mean([fc[b][k] for b in fc])), 2) for k in fc[next(iter(fc))]}
    S["forecast_median"] = {k: round(float(np.median([fc[b][k] for b in fc])), 2) for k in fc[next(iter(fc))]}

    # ---------------- fault detection: labelled test faults added to the real data
    rng = np.random.default_rng(seed)
    a, l1 = core.inject_faults(df, "2016-07-01", "2016-08-31 23:00", 10, rng)
    b_, l2 = core.inject_faults(a, "2016-09-01", "2016-12-31 23:00", 20, rng)
    inj, l3 = core.inject_faults(b_, "2017-03-01", "2017-12-31 23:00", 20, rng)
    lab = l1 + l2 + l3
    flags, ratio, normal = core.fault_flags(inj)
    S["final_rule"] = scores(flags, lab, ratio)
    S["first_review_rule"] = scores(old_rule(inj), lab, inj / core.rolling_normal(inj, "28D"))
    X = pd.concat([clf_feats(ratio, temp, c).loc[TRAIN_CLF] for c in df.columns])
    y = pd.concat([lab[c].loc[TRAIN_CLF] for c in df.columns])
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0).fit(X, y)
    prob = lambda c_: pd.DataFrame({c: c_.predict_proba(clf_feats(ratio, temp, c))[:, 1] for c in df.columns}, index=df.index)
    p = prob(clf)
    thr = max(np.arange(0.2, 0.9, 0.05), key=lambda t: scores(p > t, lab, per=VAL)["f1"])
    S["xgb_own_campus"] = dict(scores(p > thr, lab, p), threshold=round(float(thr), 2))
    if site == "Fox":
        clf_fox, thr_fox = clf, thr
    else:
        pf = prob(clf_fox)
        S["xgb_trained_on_fox"] = dict(scores(pf > thr_fox, lab, pf), threshold=round(float(thr_fox), 2))
    S["validation_2016_final_rule"] = scores(flags, lab, ratio, per=VAL)

    # ---------------- real findings (no test faults)
    uses = dict(core.buildings().query("site == @site")[["building", "use"]].values)
    nr = core.night_ratios(df.loc["2017"], uses)
    S["night_ratio_2017"] = {r.building: round(r.ratio, 3) for r in nr.itertuples()}
    S["night_worse_than_pct_2017"] = {r.building: round(r.worse_than_pct, 1) for r in nr.itertuples() if r.use == "College Classroom"}
    S["waste_2017_kwh"] = {r.building: round(r.excess_kwh) for r in nr[nr.waste_flag].itertuples()}
    nr16 = core.night_ratios(df.loc["2016"], uses)
    S["waste_2016_kwh"] = {r.building: round(r.excess_kwh) for r in nr16[nr16.waste_flag].itertuples()}
    k = core.kpis(df.loc["2017"]); k["peak_time"] = str(k["peak_time"])
    S["kpis_2017"] = {a_: (round(v, 3) if isinstance(v, float) else v) for a_, v in k.items()}
    real_flags, _, _ = core.fault_flags(df)
    rf = real_flags.loc["2017-03-01":]
    S["real_alerts_2017_per_building_week"] = round(sum(len(core.events(rf[c], gap=24)) for c in rf.columns) / rf.shape[1] / WEEKS, 2)
    print(site, "done in", round(time.time() - t0), "s", flush=True)

R["benchmark"] = {k: v for k, v in core.classroom_benchmark().items() if k in ("n", "sites", "median", "p75", "p90")}
json.dump(R, open(os.path.join(core.DATA, "validation.json"), "w"), indent=1, default=str)
print(json.dumps({s: {k: R[s][k] for k in R[s] if k not in ("forecast", "buildings")} if s != "benchmark" else R[s] for s in R},
                 indent=1, default=str))
