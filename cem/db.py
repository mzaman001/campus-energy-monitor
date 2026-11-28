"""
SQLite storage for Campus Energy Monitor.

Tables
  buildings   site, building, use, sqm
  meter_feed  every hourly reading in the data files (the "meter" side; the app never reads it directly)
  readings    readings the system has received so far (grows as the clock moves)
  test_faults demo faults added from the app (applied to readings as they arrive)
  forecasts   day-ahead forecast with an 80% range, made by the monthly-retrained model
  alerts      grouped unusual events, with status open / acknowledged / resolved
  clock       the current time of the replay, per site
  quality     data-quality actions taken when the data was loaded
"""
from __future__ import annotations
import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
from . import core

DB_PATH = os.environ.get("CEM_DB", os.path.join(core.DATA, "cem.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS buildings(site TEXT, building TEXT, use TEXT, sqm REAL, PRIMARY KEY(site, building));
CREATE TABLE IF NOT EXISTS meter_feed(site TEXT, building TEXT, ts TEXT, kwh REAL, normal REAL, PRIMARY KEY(site, building, ts));
CREATE TABLE IF NOT EXISTS test_faults(site TEXT, building TEXT, start_ts TEXT, end_ts TEXT, factor REAL);
CREATE TABLE IF NOT EXISTS readings(site TEXT, building TEXT, ts TEXT, kwh REAL, normal REAL, test_fault INTEGER DEFAULT 0,
                                    PRIMARY KEY(site, building, ts));
CREATE TABLE IF NOT EXISTS weather(site TEXT, ts TEXT, temp_c REAL, PRIMARY KEY(site, ts));
CREATE TABLE IF NOT EXISTS forecasts(site TEXT, building TEXT, ts TEXT, low REAL, forecast REAL, high REAL, model_month TEXT,
                                     PRIMARY KEY(site, building, ts));
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, site TEXT, building TEXT, kind TEXT,
                                  start_ts TEXT, end_ts TEXT, hours INTEGER, peak_ratio REAL, excess_kwh REAL,
                                  status TEXT DEFAULT 'open', note TEXT DEFAULT '', test_fault INTEGER DEFAULT 0,
                                  created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS clock(site TEXT PRIMARY KEY, now TEXT, start TEXT);
CREATE TABLE IF NOT EXISTS quality(site TEXT, check_name TEXT, building TEXT, action TEXT);
CREATE INDEX IF NOT EXISTS ix_read ON readings(site, ts);
CREATE INDEX IF NOT EXISTS ix_alert ON alerts(site, status);
"""
TS = "%Y-%m-%d %H:%M:%S"


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path, check_same_thread=False)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def _stamp() -> str:
    return datetime.now().strftime(TS)


# ------------------------------------------------------------------ clock
def get_clock(con, site: str) -> pd.Timestamp:
    r = con.execute("SELECT now FROM clock WHERE site=?", (site,)).fetchone()
    return pd.Timestamp(r[0])


def feed_end(con, site: str) -> pd.Timestamp:
    return pd.Timestamp(con.execute("SELECT MAX(ts) FROM meter_feed WHERE site=?", (site,)).fetchone()[0])


def reset(con, site: str):
    """Go back to the start of the replay: empty readings after the start, delete alerts and test faults."""
    start = con.execute("SELECT start FROM clock WHERE site=?", (site,)).fetchone()[0]
    con.execute("DELETE FROM readings WHERE site=? AND ts>?", (site, start))
    con.execute("DELETE FROM alerts WHERE site=?", (site,))
    con.execute("DELETE FROM test_faults WHERE site=?", (site,))
    con.execute("UPDATE clock SET now=? WHERE site=?", (start, site))
    con.commit()


def advance(con, site: str, hours: int) -> dict:
    """Move the clock forward: copy new meter readings into `readings`, then run the fault checks on them."""
    now = get_clock(con, site)
    new_now = min(now + pd.Timedelta(hours=hours), feed_end(con, site))
    a, b = now.strftime(TS), new_now.strftime(TS)
    n = con.execute("""INSERT OR REPLACE INTO readings
                       SELECT m.site, m.building, m.ts, m.kwh * COALESCE(t.factor, 1), m.normal, t.factor IS NOT NULL
                       FROM meter_feed m LEFT JOIN test_faults t
                         ON t.site = m.site AND t.building = m.building AND m.ts > t.start_ts AND m.ts <= t.end_ts
                       WHERE m.site=? AND m.ts>? AND m.ts<=?""", (site, a, b)).rowcount
    con.execute("UPDATE clock SET now=? WHERE site=?", (b, site))
    con.commit()
    made = detect(con, site, now - pd.Timedelta(hours=48), new_now)
    return dict(new_readings=n, new_alerts=made, now=new_now)


# ------------------------------------------------------------------ alerts
def detect(con, site: str, since: pd.Timestamp, until: pd.Timestamp) -> int:
    """Runs on readings in (since, until]. Checks:
       High use     - core.flag_rule: above 1.30 x normal for 2+ hours in a row, or above 1.50 x normal,
                      and at least 15% of the building's average hour extra
       Campus-wide  - half or more of the buildings high in the same hour (event / schedule, not a fault)
       Meter stuck  - the same value for 6+ hours, or 0 kWh for 3+ hours
       Level change - last 14 days differ from the 8 weeks before by more than 30%
       Alerts of the same kind and building less than a day apart are merged into one."""
    q = """SELECT building, ts, kwh, normal, test_fault FROM readings WHERE site=? AND ts>? AND ts<=? ORDER BY building, ts"""
    r = pd.read_sql(q, con, params=(site, since.strftime(TS), until.strftime(TS)), parse_dates=["ts"])
    if r.empty:
        return 0
    made = 0
    kwh = r.pivot(index="ts", columns="building", values="kwh")
    nor = r.pivot(index="ts", columns="building", values="normal")
    tf = r.pivot(index="ts", columns="building", values="test_fault").fillna(0)
    flags, campus = core.flag_rule(kwh / nor, extra=kwh - nor, scale=_scale(con, site, until))
    for b in kwh.columns:
        for s, e in core.events(flags[b], gap=2):
            w = flags[b].loc[s:e]
            hrs = w.index[w.values]
            excess = float((kwh.loc[hrs, b] - nor.loc[hrs, b]).sum())
            made += _upsert(con, site, b, "High use", s, e, len(hrs), float((kwh[b] / nor[b]).loc[s:e].max()), excess,
                            int(tf.loc[s:e, b].max()))
    for s, e in core.events(campus, gap=2):
        hrs = campus.loc[s:e].index[campus.loc[s:e].values]
        excess = float((kwh.loc[hrs] - nor.loc[hrs]).clip(lower=0).sum().sum())
        made += _upsert(con, site, "Campus", "Campus-wide", s, e, len(hrs),
                        float((kwh.loc[hrs].sum(axis=1) / nor.loc[hrs].sum(axis=1)).max()), excess, 0)
    for b, g in r.groupby("building"):
        g = g.set_index("ts")
        same = (g.kwh.diff() == 0) | (g.kwh == 0)
        for s, e in core.events(same, gap=1):
            w = g.loc[s:e]
            if len(w) >= 6 or (w.kwh == 0).sum() >= 3:
                made += _upsert(con, site, b, "Meter stuck", s, e, len(w), np.nan, 0.0, 0)
    for b in kwh.columns:
        h = pd.read_sql("SELECT ts, kwh FROM readings WHERE site=? AND building=? AND ts>? AND ts<=?", con,
                        params=(site, b, (until - pd.Timedelta(days=70)).strftime(TS), until.strftime(TS)),
                        parse_dates=["ts"]).set_index("ts").kwh
        if len(h) < 24 * 60:
            continue
        recent, before = h.loc[until - pd.Timedelta(days=14):].mean(), h.loc[:until - pd.Timedelta(days=14)].mean()
        change = recent / before - 1 if before else 0
        if abs(change) > 0.30:
            made += _upsert(con, site, b, "Level change", until - pd.Timedelta(days=14), until, 14 * 24, 1 + change,
                            max(0.0, float(recent - before) * 14 * 24), 0, merge_days=21)
    con.commit()
    return made


def _scale(con, site: str, until: pd.Timestamp) -> pd.Series:
    """Average hourly kWh of each building over the 4 weeks before `until`."""
    r = con.execute("""SELECT building, AVG(normal) FROM readings WHERE site=? AND ts>? AND ts<=? GROUP BY building""",
                    (site, (until - pd.Timedelta(days=28)).strftime(TS), until.strftime(TS))).fetchall()
    return pd.Series(dict(r), dtype=float)


def _upsert(con, site, b, kind, s, e, hours, peak, excess, test, merge_days: float = 1.0) -> int:
    """Merge with an existing alert of the same kind that overlaps (or is within a few hours), else insert a new one.
    Returns 1 if a new alert was created."""
    s_, e_ = pd.Timestamp(s), pd.Timestamp(e)
    row = con.execute("""SELECT id, start_ts, end_ts, peak_ratio, excess_kwh FROM alerts WHERE site=? AND building=? AND kind=?
                         AND end_ts>=? AND start_ts<=? ORDER BY id DESC LIMIT 1""",
                      (site, b, kind, (s_ - pd.Timedelta(days=merge_days)).strftime(TS), e_.strftime(TS))).fetchone()
    peak = None if peak is None or (isinstance(peak, float) and np.isnan(peak)) else float(peak)
    if row is None:
        con.execute("""INSERT INTO alerts(site, building, kind, start_ts, end_ts, hours, peak_ratio, excess_kwh, test_fault,
                       created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (site, b, kind, s_.strftime(TS), e_.strftime(TS), int(hours), peak, float(excess), int(test), _stamp(), _stamp()))
        return 1
    i, s0, e0, p0, x0 = row
    ns, ne = min(pd.Timestamp(s0), s_), max(pd.Timestamp(e0), e_)
    if kind in ("High use", "Campus-wide"):      # recompute from all readings of the merged window
        w = pd.read_sql("SELECT building, ts, kwh, normal, test_fault FROM readings WHERE site=? AND ts>=? AND ts<=?", con,
                        params=(site, (ns - pd.Timedelta(hours=1)).strftime(TS), (ne + pd.Timedelta(hours=1)).strftime(TS)))
        k = w.pivot(index="ts", columns="building", values="kwh"); n = w.pivot(index="ts", columns="building", values="normal")
        fl, cw = core.flag_rule(k / n, extra=k - n, scale=_scale(con, site, ne))
        win = slice(ns.strftime(TS), ne.strftime(TS))
        if kind == "High use":
            hrs = fl[b].loc[win]; hrs = hrs.index[hrs.values]
            hours, excess = len(hrs), float((k.loc[hrs, b] - n.loc[hrs, b]).sum())
            peak = float((k[b] / n[b]).loc[win].max())
            test = int(w[(w.building == b)].test_fault.max())
        else:
            hrs = cw.loc[win]; hrs = hrs.index[hrs.values]
            hours, excess = len(hrs), float((k.loc[hrs] - n.loc[hrs]).clip(lower=0).sum().sum())
            peak = float((k.loc[hrs].sum(axis=1) / n.loc[hrs].sum(axis=1)).max()) if len(hrs) else peak
    elif kind == "Meter stuck":
        hours = int((ne - ns) / pd.Timedelta(hours=1)) + 1
    else:                             # level change keeps the biggest change seen
        if p0 is not None and peak is not None and abs(p0 - 1) > abs(peak - 1):
            peak = p0
        excess = max(x0 or 0.0, excess)
    con.execute("""UPDATE alerts SET start_ts=?, end_ts=?, hours=?, peak_ratio=?, excess_kwh=?, test_fault=MAX(test_fault, ?),
                   updated_at=? WHERE id=?""", (ns.strftime(TS), ne.strftime(TS), int(hours), peak, float(excess), int(test), _stamp(), i))
    return 0


def alerts(con, site: str, status: str | None = None) -> pd.DataFrame:
    """Alerts with a priority. Priority compares the extra energy with a normal day of that building
       (of the whole campus for campus-wide alerts): High >= 10% (and every stuck meter / level change), Medium >= 3%, Low otherwise."""
    q = "SELECT * FROM alerts WHERE site=?" + (" AND status=?" if status else "") + " ORDER BY start_ts DESC"
    a = pd.read_sql(q, con, params=(site, status) if status else (site,), parse_dates=["start_ts", "end_ts"])
    daily = dict(con.execute("SELECT building, AVG(kwh) * 24 FROM meter_feed WHERE site=? GROUP BY building", (site,)).fetchall())
    daily["Campus"] = sum(daily.values())
    share = a.excess_kwh / a.building.map(daily)
    a["day_share"] = share
    a["priority"] = np.where(a.kind.isin(["Meter stuck", "Level change"]), "High",
                             np.where(share >= 0.10, "High", np.where(share >= 0.03, "Medium", "Low")))
    a["inr"] = a.excess_kwh * core.TARIFF_INR
    return a


def set_status(con, alert_id: int, status: str, note: str = ""):
    con.execute("UPDATE alerts SET status=?, note=?, updated_at=? WHERE id=?", (status, note, _stamp(), int(alert_id)))
    con.commit()


def add_test_fault(con, site: str, building: str, hours: int = 8, factor: float = 1.5) -> pd.Timestamp:
    """Demo: make the next `hours` meter readings of one building 1.5x higher (as if something was left on)."""
    now = get_clock(con, site)
    con.execute("INSERT INTO test_faults VALUES(?,?,?,?,?)",
                (site, building, now.strftime(TS), (now + pd.Timedelta(hours=hours)).strftime(TS), factor))
    con.commit()
    return now


# ------------------------------------------------------------------ reads
def readings(con, site: str, start=None, end=None) -> pd.DataFrame:
    now = get_clock(con, site)
    end = min(pd.Timestamp(end), now) if end is not None else now
    start = pd.Timestamp(start) if start is not None else end - pd.Timedelta(days=28)
    return pd.read_sql("SELECT building, ts, kwh, normal, test_fault FROM readings WHERE site=? AND ts>? AND ts<=?", con,
                       params=(site, start.strftime(TS), end.strftime(TS)), parse_dates=["ts"])


def wide(con, site: str, start=None, end=None, col: str = "kwh") -> pd.DataFrame:
    r = readings(con, site, start, end)
    return r.pivot(index="ts", columns="building", values=col).sort_index()


def forecasts(con, site: str, start, end) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM forecasts WHERE site=? AND ts>? AND ts<=?", con,
                       params=(site, pd.Timestamp(start).strftime(TS), pd.Timestamp(end).strftime(TS)), parse_dates=["ts"])


def building_table(con, site: str) -> pd.DataFrame:
    return pd.read_sql("SELECT building, use, sqm FROM buildings WHERE site=?", con, params=(site,))


def quality(con, site: str) -> pd.DataFrame:
    return pd.read_sql("SELECT check_name AS 'check', building, action FROM quality WHERE site=?", con, params=(site,))


def temps(con, site: str, start, end) -> pd.Series:
    return pd.read_sql("SELECT ts, temp_c FROM weather WHERE site=? AND ts>? AND ts<=?", con,
                       params=(site, pd.Timestamp(start).strftime(TS), pd.Timestamp(end).strftime(TS)),
                       parse_dates=["ts"]).set_index("ts").temp_c
