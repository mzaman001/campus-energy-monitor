"""
Campus Energy Monitor - core analysis
All functions work on a "wide" hourly table: one column per building (kWh), DatetimeIndex.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import holidays
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TARIFF_INR = 9.0            # assumed price per kWh (illustrative)
RULE_K = 1.30               # an hour is "high" above 1.30 x normal   } both tuned on Fox 2016 validation data
SPIKE_K = 1.50              # a single high hour needs 1.50 x normal  }  (scripts/experiments/fault_methods.py)
NORMAL_WINDOW = "14D"       # normal = the larger of the 14-day and 56-day medians (same hour, same day type),
NORMAL_LONG_WINDOW = "56D"  # so a building re-opening after a closure is not reported as a fault
CAMPUS_SHARE = 0.5          # if half or more of the buildings are high in the same hour, it is a campus-wide event
MIN_EXCESS = 0.15           # and the extra kWh must be at least 15% of the building's average hour (ignores tiny night blips)
NIGHT = (22, 6)             # night = 22:00-06:00
SITE_HOLIDAYS = {"Fox": "US", "Wolf": "IE"}


# ------------------------------------------------------------------ loading
def buildings() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "buildings.csv"))


def load_site(site: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(os.path.join(DATA, f"{site.lower()}.csv"), parse_dates=["timestamp"], index_col="timestamp")
    temp = df.pop("temp_c").interpolate(limit=6).ffill().bfill()
    return df, temp


def is_night(idx: pd.DatetimeIndex) -> np.ndarray:
    h = idx.hour
    return (h >= NIGHT[0]) | (h < NIGHT[1])


def day_type(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.where(idx.dayofweek < 5, 0, 1)


# ------------------------------------------------------------------ data quality
def audit(raw: pd.DataFrame) -> pd.DataFrame:
    out = []
    for b in raw.columns:
        s = raw[b]
        flat = (s.diff() == 0).astype(int)
        g = (flat.diff() != 0).cumsum()
        fr = flat.groupby(g).sum()
        out.append(dict(building=b, hours=len(s), missing=int(s.isna().sum()), exact_zero=int((s == 0).sum()),
                        flat_hours=int(fr[fr >= 5].sum()), negative=int((s < 0).sum())))
    return pd.DataFrame(out)


def clean(raw: pd.DataFrame, max_gap: int = 3, zero_share: float = 0.05):
    """Returns cleaned table, list of rejected meters, and a log of actions."""
    log = []
    a = audit(raw)
    rejected = a.loc[a.exact_zero / a.hours > zero_share, "building"].tolist()
    for b in rejected:
        log.append(dict(check="False zeros", building=b, action=f"Meter rejected (> {zero_share:.0%} readings are exactly 0 kWh)"))
    df = raw.drop(columns=rejected).copy()
    neg = (df < 0)
    if neg.values.any():
        df = df.mask(neg)
        log.append(dict(check="Negative values", building="several", action=f"{int(neg.values.sum())} readings set to missing"))
    before = df.isna().sum()
    df = df.interpolate(limit=max_gap, limit_direction="both")
    for b in df.columns:
        filled = int(before[b] - df[b].isna().sum())
        if filled:
            log.append(dict(check="Missing values", building=b, action=f"{filled} hour{'s' if filled != 1 else ''} filled by interpolation (gaps <= {max_gap} h)"))
    tot = df.sum(axis=1)
    dip = tot < tot.rolling(24, center=True, min_periods=12).median() * 0.5
    if dip.any():
        # every meter drops at the same moment: a logging/supply glitch, not real use -> replace like a gap
        df = df.mask(np.repeat(dip.values[:, None], df.shape[1], axis=1)).interpolate(limit=6, limit_direction="both")
        log.append(dict(check="Site-wide dips", building="all",
                        action=f"{int(dip.sum())} hour{'s' if int(dip.sum()) != 1 else ''} where all meters fell below half of normal together; replaced by interpolation"))
    return df, rejected, pd.DataFrame(log), dip


# ------------------------------------------------------------------ KPIs and waste
def kpis(df: pd.DataFrame) -> dict:
    tot = df.sum(axis=1)
    e = float(df.values.sum())
    return dict(total_kwh=e, cost_inr=e * TARIFF_INR, peak_kw=float(tot.max()), peak_time=tot.idxmax(),
                offhours_share=float(df[is_night(df.index)].values.sum() / e) if e else 0.0,
                avg_daily_kwh=e / max(1, len(np.unique(df.index.date))))


def classroom_benchmark() -> dict:
    """Night/day ratio of 92 college classroom buildings on 8 BDG2 campuses (2016), made by
    scripts/experiments/classroom_benchmark.py. Median = a typical classroom, 90th percentile = the waste line."""
    import json
    return json.load(open(os.path.join(DATA, "classroom_benchmark.json")))


def night_ratios(df: pd.DataFrame, uses: dict) -> pd.DataFrame:
    """Night (22-06) power / weekday daytime (09-17) power for each building.
    A classroom building is flagged when its ratio is worse than 90% of the 92 benchmark classrooms;
    the saving is what it would use at night if it were a typical (median) classroom."""
    bm = classroom_benchmark()
    idx = df.index
    day = (idx.hour >= 9) & (idx.hour < 17) & (idx.dayofweek < 5)
    night = is_night(idx)
    rows = []
    for b in df.columns:
        d, n = df.loc[day, b].mean(), df.loc[night, b].mean()
        rows.append(dict(building=b, use=uses.get(b, ""), day_kw=d, night_kw=n, ratio=n / d if d else np.nan,
                         night_kwh=float(df.loc[night, b].sum()), night_hours=int(night.sum())))
    r = pd.DataFrame(rows)
    r["peer_ratio"] = bm["median"]
    r["waste_line"] = bm["p90"]
    r["worse_than_pct"] = [float(np.mean(np.array(bm["ratios"]) < x)) * 100 if pd.notna(x) else np.nan for x in r.ratio]
    r["waste_flag"] = (r.use == "College Classroom") & (r.ratio > bm["p90"])
    r["excess_kwh"] = np.where(r.waste_flag, (r.night_kw - bm["median"] * r.day_kw) * r.night_hours, 0.0)
    r["excess_inr"] = r.excess_kwh * TARIFF_INR
    return r


# ------------------------------------------------------------------ fault detection
def rolling_normal(df: pd.DataFrame, window: str = NORMAL_WINDOW) -> pd.DataFrame:
    """Normal value = median of the same building, same hour, same day type over the previous 14 days."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    dt = day_type(df.index)
    for h in range(24):
        for t in (0, 1):
            m = (df.index.hour == h) & (dt == t)
            sub = df[m]
            out.loc[sub.index] = sub.shift(1).rolling(window, min_periods=3).median().values
    return out


def flag_rule(ratio: pd.DataFrame, k: float = RULE_K, k2: float = SPIKE_K, share: float = CAMPUS_SHARE,
              extra: pd.DataFrame | None = None, scale=None, min_excess: float = MIN_EXCESS):
    """The fault rule on a table of ratios (actual / normal).
    1. an hour is high when ratio > k;
    2. it becomes a fault flag if the hour before or after is also high, or if ratio > k2 (a sharp spike);
    3. the extra kWh (actual - normal) must be at least `min_excess` x the building's average hourly use (`scale`),
       so a 10 -> 15 kWh change at night in a 100 kWh building is ignored;
    4. hours when half or more of the buildings are high are campus-wide events (exam, event, schedule), not faults.
    Returns (fault_flags, campus_wide_hours)."""
    hi = (ratio > k).fillna(False)
    two = hi & (hi.shift(1, fill_value=False) | hi.shift(-1, fill_value=False))
    flags = two | (ratio > k2).fillna(False)
    if extra is not None and scale is not None:
        flags = flags & (extra >= min_excess * scale).fillna(False)
    campus = hi.mean(axis=1) >= share
    flags = flags & ~np.repeat(campus.values[:, None], flags.shape[1], axis=1)
    return flags, campus


def normal_values(df: pd.DataFrame) -> pd.DataFrame:
    """Normal value used by the fault check: the larger of the 2-week and 8-week medians
    (same building, same hour, same day type). Follows rises within 2 weeks; ignores short closures."""
    n14, n56 = rolling_normal(df, NORMAL_WINDOW), rolling_normal(df, NORMAL_LONG_WINDOW)
    return np.maximum(n14, n56.fillna(n14))


def fault_flags(df: pd.DataFrame, k: float = RULE_K):
    normal = normal_values(df)
    ratio = df / normal
    scale = normal.rolling(24 * 28, min_periods=24).mean()     # the building's average hour over the last 4 weeks
    flags, campus = flag_rule(ratio, k, extra=df - normal, scale=scale)
    return flags, ratio, normal


def events(flags: pd.Series, gap: int = 2) -> list[tuple]:
    """Group flagged hours into events (hours closer than `gap` h join one event). Returns (start, end) pairs."""
    t = flags.index[flags.values.astype(bool)]
    if not len(t):
        return []
    out, s, e = [], t[0], t[0]
    for x in t[1:]:
        if (x - e) <= pd.Timedelta(hours=gap):
            e = x
        else:
            out.append((s, e)); s = e = x
    out.append((s, e))
    return out


def inject_faults(df: pd.DataFrame, start, end, n_per_building: int, rng):
    """Adds labelled faults (spikes and stuck-on loads) so detectors can be scored. Returns (modified, labels)."""
    inj = df.copy()
    lab = pd.DataFrame(0, index=df.index, columns=df.columns)
    idx_all = df.loc[start:end].index
    for b in df.columns:
        for _ in range(n_per_building):
            if rng.random() < 0.5:
                st = int(rng.integers(0, len(idx_all) - 4)); idx = idx_all[st:st + int(rng.integers(1, 4))]
                inj.loc[idx, b] = df.loc[idx, b] * float(rng.uniform(1.6, 2.5))
            else:
                st = int(rng.integers(0, len(idx_all) - 25)); idx = idx_all[st:st + int(rng.integers(6, 25))]
                inj.loc[idx, b] = df.loc[idx, b] * float(rng.uniform(1.3, 1.6))
            lab.loc[idx, b] = 1
    return inj, lab


# ------------------------------------------------------------------ forecasting
QUANTILES = [0.1, 0.5, 0.9]


def forecast_features(y: pd.Series, temp: pd.Series, country: str) -> pd.DataFrame:
    hol = holidays.country_holidays(country, years=sorted(set(y.index.year)))
    f = pd.DataFrame({"y": y, "temp": temp.reindex(y.index)})
    f["hour"] = f.index.hour
    f["dow"] = f.index.dayofweek
    f["month"] = f.index.month
    f["holiday"] = [int(d in hol) for d in f.index.date]
    f["lag24"] = y.shift(24)
    f["lag48"] = y.shift(48)
    f["lag168"] = y.shift(168)
    f["mean24_lag24"] = y.shift(24).rolling(24).mean()
    # level = average of the 7 days that end yesterday. The "scaled" model predicts y / level,
    # so a building whose use suddenly halves (or doubles) is followed within days, not months.
    f["level"] = y.shift(24).rolling(168).mean().clip(lower=0.1)
    for c in ["lag24", "lag48", "lag168", "mean24_lag24"]:
        f[c + "_s"] = f[c] / f["level"]
    f["y_s"] = f["y"] / f["level"]
    return f


FEATURES_RAW = ["temp", "hour", "dow", "month", "holiday", "lag24", "lag48", "lag168", "mean24_lag24"]
FEATURES_SCALED = ["temp", "hour", "dow", "month", "holiday", "lag24_s", "lag48_s", "lag168_s", "mean24_lag24_s"]
FORECAST_MODE = "scaled"      # chosen on 2016 validation data (scripts/experiments/forecast_modes.py)
HALF_LIFE_DAYS = None         # weight of old training data halves every N days (None = all data equal)


def _cols(mode):
    return (FEATURES_SCALED, "y_s") if mode == "scaled" else (FEATURES_RAW, "y")


def fit_forecaster(y: pd.Series, temp: pd.Series, country: str, end, calib_days: int = 61, mode: str | None = None,
                   half_life_days: float | None = "default"):
    """Quantile XGBoost (10th/50th/90th percentile). The last `calib_days` before `end` are held out
    to calibrate the band width (split-conformal), so the 80% band really covers about 80%."""
    mode = mode or FORECAST_MODE
    half_life_days = HALF_LIFE_DAYS if half_life_days == "default" else half_life_days
    X, t = _cols(mode)
    f = forecast_features(y, temp, country).dropna().loc[:end]
    cut = f.index[-1] - pd.Timedelta(days=calib_days)
    tr, ca = f.loc[:cut], f.loc[cut + pd.Timedelta(hours=1):]
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), n_estimators=500,
                         learning_rate=0.03, max_depth=5, subsample=0.9, colsample_bytree=0.9, random_state=0)
    w = None
    if half_life_days:                 # recent weeks count more, so the model follows a building that changed
        age = (tr.index[-1] - tr.index) / pd.Timedelta(days=1)
        w = 0.5 ** (age / half_life_days)
    m.fit(tr[X], tr[t], sample_weight=w)
    m.cem_mode, m.cem_widen = mode, 0.0
    p = _raw_predict(m, ca)
    score = np.maximum(p[:, 0] - ca["y"].values, ca["y"].values - p[:, 2])   # how far outside the band (kWh)
    n = len(score)
    m.cem_widen = float(np.quantile(score, min(1.0, np.ceil((n + 1) * 0.8) / n)))
    return m


def _raw_predict(m, f):
    X, _ = _cols(m.cem_mode)
    p = np.sort(m.predict(f[X]), axis=1)                      # keep q10 <= q50 <= q90
    if m.cem_mode == "scaled":
        p = p * f["level"].values[:, None]
    return p


def predict(model, y: pd.Series, temp: pd.Series, country: str, start=None, end=None) -> pd.DataFrame:
    X, _ = _cols(model.cem_mode)
    f = forecast_features(y, temp, country).dropna(subset=X + ["level"]).loc[start:end]
    p = _raw_predict(model, f)
    w = model.cem_widen
    return pd.DataFrame({"actual": f["y"], "low": np.maximum(0, p[:, 0] - w), "forecast": p[:, 1],
                         "high": p[:, 2] + w}, index=f.index)


def forecast_metrics(pr: pd.DataFrame, naive: pd.Series | None = None) -> dict:
    """MAPE skips hours with < 1 kWh (division by ~0). CV(RMSE) is the ASHRAE Guideline 14 measure."""
    ok = pr.actual.notna().values
    a, p, lo, hi = pr.actual.values[ok], pr.forecast.values[ok], pr.low.values[ok], pr.high.values[ok]
    nz = a >= 1
    out = dict(mape=float(np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100),
               cvrmse=float(np.sqrt(np.mean((a - p) ** 2)) / np.mean(a) * 100),
               coverage80=float(np.mean((a >= lo) & (a <= hi)) * 100))
    if naive is not None:
        n = naive.values[ok]; g = ~np.isnan(n)
        out["naive_mape"] = float(np.mean(np.abs((a[nz & g] - n[nz & g]) / a[nz & g])) * 100)
        out["naive_cvrmse"] = float(np.sqrt(np.mean((a[g] - n[g]) ** 2)) / np.mean(a[g]) * 100)
    return out


# ------------------------------------------------------------------ recommendations
def recommendations(nr: pd.DataFrame, open_faults: pd.DataFrame | None = None, peak_hour: int | None = None) -> list[dict]:
    recs = []
    for _, r in nr[nr.waste_flag].sort_values("excess_kwh", ascending=False).iterrows():
        recs.append(dict(priority=0, kind="Night waste", building=r.building, kwh=r.excess_kwh, inr=r.excess_inr,
                         text=f"Check the night schedule of {r.building}: night use is {r.ratio:.0%} of daytime "
                              f"(normal classroom {r.peer_ratio:.0%}). Saving about {r.excess_kwh:,.0f} kWh "
                              f"(₹{r.excess_inr:,.0f}) in this period."))
    if open_faults is not None and len(open_faults):
        g = open_faults.groupby("building").agg(hours=("ts", "count"), excess=("excess_kwh", "sum")).sort_values("excess", ascending=False)
        for b, r in g.iterrows():
            recs.append(dict(priority=1, kind="Possible fault", building=b, kwh=r.excess, inr=r.excess * TARIFF_INR,
                             text=f"Inspect {b}: {int(r.hours)} unusual hours, about {r.excess:,.0f} kWh above normal."))
    if peak_hour is not None:
        recs.append(dict(priority=2, kind="Peak demand", building="Campus", kwh=0.0, inr=0.0,
                         text=f"Demand peaks around {peak_hour:02d}:00. Run pumps, water heating and laundry outside 09:00-17:00."))
    recs.sort(key=lambda r: (r["priority"], -r["kwh"]))
    for i, r in enumerate(recs, 1):
        r["rank"] = i
    return recs


# ------------------------------------------------------------------ fault classifier (XGBoost)
def clf_features(ratio: pd.Series, temp: pd.Series) -> pd.DataFrame:
    r = ratio; h = r.index.hour
    return pd.DataFrame({"r": r, "d1": r.diff(), "r_prev": r.shift(1), "r_mean3": r.rolling(3, center=True, min_periods=1).mean(),
                         "r_roll6": r.rolling(6, min_periods=1).mean(), "hs": np.sin(2 * np.pi * h / 24), "hc": np.cos(2 * np.pi * h / 24),
                         "we": (r.index.dayofweek >= 5).astype(int), "temp": temp.reindex(r.index).values}, index=r.index)


def fit_fault_classifier(ratio_df: pd.DataFrame, labels: pd.DataFrame, temp: pd.Series, start, end):
    X = pd.concat([clf_features(ratio_df[b], temp).loc[start:end] for b in ratio_df.columns])
    y = pd.concat([labels[b].loc[start:end] for b in ratio_df.columns])
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0).fit(X, y)


def fault_probability(clf, ratio_df: pd.DataFrame, temp: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({b: clf.predict_proba(clf_features(ratio_df[b], temp))[:, 1] for b in ratio_df.columns}, index=ratio_df.index)
