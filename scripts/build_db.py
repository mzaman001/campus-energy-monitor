"""Builds data/cem.db from the data files: cleaning, normal values, monthly-retrained forecasts for 2017.
Run once (takes a few minutes):  python scripts/build_db.py"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from cem import core, db

START = "2017-03-01 00:00:00"      # the replay starts here; everything before is history
if os.path.exists(db.DB_PATH):
    os.remove(db.DB_PATH)
con = db.connect()
bt = core.buildings()
for site in ["Fox", "Wolf"]:
    t0 = time.time()
    raw, temp = core.load_site(site)
    df, rejected, log, dip = core.clean(raw)
    country = core.SITE_HOLIDAYS[site]
    normal = core.normal_values(df)
    long = (df.stack().rename("kwh").to_frame().join(normal.stack().rename("normal"))).reset_index()
    long.columns = ["ts", "building", "kwh", "normal"]
    long["site"] = site
    long["ts"] = long.ts.dt.strftime(db.TS)
    long[["site", "building", "ts", "kwh", "normal"]].to_sql("meter_feed", con, if_exists="append", index=False)
    con.execute("""INSERT INTO readings SELECT site, building, ts, kwh, normal, 0 FROM meter_feed WHERE site=? AND ts<=?""", (site, START))
    w = temp.rename("temp_c").reset_index(); w.columns = ["ts", "temp_c"]; w["site"] = site; w["ts"] = w.ts.dt.strftime(db.TS)
    w[["site", "ts", "temp_c"]].to_sql("weather", con, if_exists="append", index=False)
    b = bt[bt.site == site][["site", "building", "use", "sqm"]]
    b[b.building.isin(df.columns)].to_sql("buildings", con, if_exists="append", index=False)
    if len(log):
        q = log.rename(columns={"check": "check_name"}); q["site"] = site
        q[["site", "check_name", "building", "action"]].to_sql("quality", con, if_exists="append", index=False)
    # forecasts: retrain at the start of each month on everything before it
    series = dict(df.items()); series["Campus"] = df.sum(axis=1)
    rows = []
    for name, y in series.items():
        for ms in pd.date_range("2017-01-01", "2017-12-01", freq="MS"):
            m = core.fit_forecaster(y, temp, country, end=ms - pd.Timedelta(hours=1))
            pr = core.predict(m, y, temp, country, start=ms, end=ms + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23))
            pr = pr.drop(columns="actual").reset_index(names="ts")
            pr["building"] = name; pr["site"] = site; pr["model_month"] = ms.strftime("%Y-%m")
            rows.append(pr)
    fc = pd.concat(rows); fc["ts"] = fc.ts.dt.strftime(db.TS)
    fc[["site", "building", "ts", "low", "forecast", "high", "model_month"]].to_sql("forecasts", con, if_exists="append", index=False)
    con.execute("INSERT INTO clock VALUES(?,?,?)", (site, START, START))
    con.commit()
    print(site, "built in", round(time.time() - t0), "s;", len(long), "readings;", len(fc), "forecast rows")
con.execute("VACUUM")
print("saved", db.DB_PATH, round(os.path.getsize(db.DB_PATH) / 1e6, 1), "MB")
