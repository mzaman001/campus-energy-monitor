"""
Campus Energy Monitor - Streamlit app
Run:  streamlit run app.py
"""
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cem import core, db, assistant as A

st.set_page_config(page_title="Campus Energy Monitor", page_icon="⚡", layout="wide")

BRAND, ACCENT, BAD, OK, MUTED, LINE = "#1F5FAD", "#D9822B", "#C0392B", "#2E7D32", "#5F6670", "#DADDE2"
SITES = {"Fox": "Campus A - Fox (USA)", "Wolf": "Campus B - Wolf (Ireland)"}

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1280px;}
  h1, h2, h3 {letter-spacing: -0.01em;}
  div[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #DADDE2; border-radius: 8px; padding: 10px 14px;}
  div[data-testid="stMetricLabel"] p {color: #5F6670; font-size: 0.82rem;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  @media (max-width: 1200px) {
    div[data-testid="stMetricValue"] {font-size: 1.05rem;}
    div[data-testid="stMetricValue"] > div, div[data-testid="stMetricLabel"] p, div[data-testid="stMetricDelta"] div
      {white-space: normal !important; overflow: visible !important; text-overflow: clip !important;}
    div[data-testid="stMetric"] {padding: 8px 8px;}
  }
  .tag {display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.78rem; font-weight:600;}
  .High {background:#FBEAE8; color:#C0392B;} .Medium {background:#FBEFE2; color:#B26A00;} .Low {background:#ECEEF1; color:#5F6670;}
  .note {color:#5F6670; font-size:0.86rem;}
  .card {background:#FFFFFF; border:1px solid #DADDE2; border-radius:8px; padding:12px 16px; margin-bottom:8px;}
  .card b.kwh {color:#1F5FAD;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def connection():
    if not os.path.exists(db.DB_PATH):
        st.error("Database not found. Run:  python scripts/build_db.py")
        st.stop()
    return db.connect()


con = connection()


def layout(fig, h=340, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1F2328"), hovermode="x unified",
                      showlegend=legend, legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(showgrid=True, gridcolor="#ECEEF1", linecolor=LINE)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEEF1", linecolor=LINE, rangemode="tozero")
    return fig


def tag(p):
    return f'<span class="tag {p}">{p}</span>'


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚡ Campus Energy Monitor")
    site = st.selectbox("Campus", list(SITES), format_func=SITES.get)
    page = st.radio("Page", ["Overview", "Buildings", "Alerts", "Forecast", "AI Assistant", "Data quality", "Model accuracy"],
                    label_visibility="collapsed")
    st.divider()
    now = db.get_clock(con, site)
    st.markdown(f"**System time**  \n{now:%a %d %b %Y, %H:%M}")
    st.caption("Replay of real 2017 meter data. Moving the clock sends new readings into the system, "
               "which then runs the checks and makes alerts.")
    c1, c2, c3 = st.columns(3)
    step = None
    if c1.button("+1h", width="stretch"): step = 1
    if c2.button("+1d", width="stretch"): step = 24
    if c3.button("+7d", width="stretch"): step = 168
    if step:
        with st.spinner("Receiving readings and checking..."):
            r = db.advance(con, site, step)
        st.toast(f"{r['new_readings']} new readings, {r['new_alerts']} new alert(s)")
        st.rerun()
    with st.expander("Demo: add a test fault"):
        bl = db.building_table(con, site).building.tolist()
        tb = st.selectbox("Building", bl, key="tf_b")
        th = st.slider("Hours", 2, 24, 8)
        if st.button("Add fault (1.5x use)"):
            db.add_test_fault(con, site, tb, th, 1.5)
            st.success(f"Next {th} h of {tb} will read 1.5x higher. Move the clock to see the alert.")
        if st.button("Reset replay to 1 Mar 2017"):
            db.reset(con, site)
            st.session_state.pop("chat_" + site, None)
            st.rerun()
    st.caption(f"Tariff used for ₹: ₹{core.TARIFF_INR:.0f}/kWh (assumed). Data: Building Data Genome Project 2.")
    st.caption("App version: 28 Nov 2026 (v4)")

now = db.get_clock(con, site)
bt = db.building_table(con, site)
uses = dict(bt[["building", "use"]].values)
AL = A.alerts_view(con, site)


def action_alerts():
    """Open High/Medium alerts that were still happening in the last 14 days."""
    a = AL[(AL.status == "open") & (AL.priority != "Low") & (AL.end_ts >= now - pd.Timedelta(days=14))].copy()
    a["p"] = a.priority.map({"High": 0, "Medium": 1})
    return a.sort_values(["p", "excess_kwh"], ascending=[True, False])


# ------------------------------------------------------------------ pages
def overview():
    st.markdown(f"## {SITES[site]}")
    st.markdown(f'<p class="note">Last 7 days up to {now:%d %b %Y %H:%M} · {len(bt)} buildings</p>', unsafe_allow_html=True)
    w = db.wide(con, site, now - pd.Timedelta(days=14), now)
    last, prev = w.loc[now - pd.Timedelta(days=7):], w.loc[:now - pd.Timedelta(days=7)]
    k, kp = core.kpis(last), core.kpis(prev)
    act = action_alerts()
    c = st.columns(5)
    c[0].metric("Energy used", f"{k['total_kwh']/1000:,.1f} MWh", f"{(k['total_kwh']/kp['total_kwh']-1)*100:+.1f}% vs week before",
                delta_color="inverse")
    c[1].metric("Cost", A.inr(k["cost_inr"]))
    c[2].metric("Peak demand", f"{k['peak_kw']:,.0f} kW", f"{k['peak_time']:%a %H:%M}", delta_color="off")
    c[3].metric("Used at night (22-06)", f"{k['offhours_share']*100:.1f}%")
    c[4].metric("Alerts to act on", len(act), f"{(act.priority=='High').sum()} high", delta_color="off")

    left, right = st.columns([2, 1])
    with left:
        st.markdown("#### Campus use: last 7 days and next 24 hours")
        tot = last.sum(axis=1)
        f = db.forecasts(con, site, now - pd.Timedelta(days=7), now + pd.Timedelta(hours=24))
        fc = f[f.building == "Campus"].set_index("ts")
        fut = fc.loc[fc.index > now]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fut.index, y=fut.high, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut.index, y=fut.low, fill="tonexty", fillcolor="rgba(217,130,43,0.18)", line=dict(width=0),
                                 name="80% range"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc.forecast, name="Forecast", line=dict(color=ACCENT, width=1.6, dash="dot")))
        fig.add_trace(go.Scatter(x=tot.index, y=tot.values, name="Actual", line=dict(color=BRAND, width=2)))
        fig.add_vline(x=now, line=dict(color=MUTED, width=1, dash="dash"))
        st.plotly_chart(layout(fig, 330).update_yaxes(title="kWh per hour"), width="stretch")
    with right:
        st.markdown("#### What to do first")
        nr = core.night_ratios(db.wide(con, site, now - pd.Timedelta(days=28), now), uses)
        recs = []
        for r in nr[nr.waste_flag].sort_values("excess_kwh", ascending=False).itertuples():
            recs.append(("Night waste", r.building, r.excess_kwh,
                         f"Night use is {r.ratio:.0%} of daytime - worse than {r.worse_than_pct:.0f}% of 92 similar classrooms "
                         f"(typical {r.peer_ratio:.0%}). Check HVAC/lighting schedule."))
        for r in act.head(4).itertuples():
            if r.kind == "Level change":
                txt = f"Last 14 days are {abs(r.peak_ratio-1):.0%} {'higher' if r.peak_ratio > 1 else 'lower'} than the 8 weeks before. Ask what changed."
            elif r.kind == "Meter stuck":
                txt = f"Same reading for {r.hours} h from {r.start_ts:%a %d %b %H:%M}. Check the meter."
            else:
                why = "many buildings at once, likely an event" if r.campus_wide else f"up to {r.peak_ratio:.1f}x normal"
                txt = f"{r.start_ts:%a %d %b %H:%M}, {r.hours} unusual h, {why}."
            recs.append((r.kind, r.building, r.excess_kwh, txt))
        if not recs:
            st.info("Nothing needs action right now.")
        for i, (kind, b, kwh, txt) in enumerate(recs[:5], 1):
            money = f' · <b class="kwh">{kwh:,.0f} kWh ≈ {A.inr(kwh*core.TARIFF_INR)}</b>' if kwh else ""
            st.markdown(f'<div class="card"><b>{i}. {b}</b> — {kind}{money}<br><span class="note">{txt}</span></div>',
                        unsafe_allow_html=True)
        st.caption("Night-waste savings are for the last 28 days.")

    st.markdown("#### When each building uses power (average kWh by hour, last 28 days)")
    w28 = db.wide(con, site, now - pd.Timedelta(days=28), now)
    hm = w28.groupby(w28.index.hour).mean().T
    hm = hm.div(hm.max(axis=1), axis=0)
    fig = go.Figure(go.Heatmap(z=hm.values, x=[f"{h:02d}" for h in hm.columns], y=hm.index, colorscale="Blues",
                               colorbar=dict(title="share of<br>own peak"), hovertemplate="%{y} %{x}:00 → %{z:.0%}<extra></extra>"))
    st.plotly_chart(layout(fig, 300, legend=False).update_xaxes(title="hour of day"), width="stretch")
    st.caption("Each row is scaled to that building's own busiest hour. Dark cells at night mean the building does not switch down.")


def buildings_page():
    st.markdown("## Buildings")
    b = st.selectbox("Building", bt.building, format_func=lambda x: f"{x} ({uses[x]})")
    days = st.select_slider("Show last", [3, 7, 14, 28], value=7, format_func=lambda d: f"{d} days")
    r = db.readings(con, site, now - pd.Timedelta(days=days), now)
    r = r[r.building == b].set_index("ts")
    fl = db.alerts(con, site)
    hi = r[r.kwh > core.RULE_K * r.normal]
    hours_flagged = set()
    for a_ in fl[(fl.building == b) & (fl.kind == "High use")].itertuples():
        hours_flagged |= set(r.loc[a_.start_ts:a_.end_ts].index)
    hi = hi[hi.index.isin(hours_flagged)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.index, y=r.normal * core.RULE_K, name=f"Alert line ({core.RULE_K}x normal)",
                             line=dict(color=BAD, width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=r.index, y=r.normal, name="Normal", line=dict(color=MUTED, width=1.4)))
    fig.add_trace(go.Scatter(x=r.index, y=r.kwh, name="Actual", line=dict(color=BRAND, width=2)))
    fig.add_trace(go.Scatter(x=hi.index, y=hi.kwh, mode="markers", name="Unusual hour", marker=dict(color=BAD, size=7)))
    st.plotly_chart(layout(fig, 360).update_yaxes(title="kWh"), width="stretch")
    st.caption(f"Normal = median of the same hour and day type (weekday/weekend) over the last 2 weeks, or over the last 8 weeks if that is higher "
               f"(so re-opening after a closure is not a fault). "
               f"Red dots = hours in a fault alert: above {core.RULE_K}x normal for 2+ hours in a row, or above {core.SPIKE_K}x for one hour, "
               f"and at least {core.MIN_EXCESS:.0%} of the building's average hour extra.")

    st.markdown("#### Night use compared with daytime (last 28 days)")
    nr = core.night_ratios(db.wide(con, site, now - pd.Timedelta(days=28), now), uses).sort_values("ratio")
    col = [BAD if f else (BRAND if u == "College Classroom" else "#9AA5B1") for f, u in zip(nr.waste_flag, nr.use)]
    fig = go.Figure(go.Bar(x=nr.ratio * 100, y=nr.building, orientation="h", marker_color=col,
                           text=[f"{v:.0f}%" for v in nr.ratio * 100], textposition="outside",
                           hovertemplate="%{y}: night = %{x:.0f}% of day<extra></extra>"))
    med, line = nr.peer_ratio.iloc[0] * 100, nr.waste_line.iloc[0] * 100
    fig.add_vline(x=med, line=dict(color=OK, dash="dash"))
    fig.add_vline(x=line, line=dict(color=BAD, dash="dot"))
    fig.add_annotation(x=med, y=1.02, yref="paper", text=f"typical classroom {med:.0f}%", showarrow=False, xanchor="right",
                       yanchor="bottom", font=dict(color=OK, size=11))
    fig.add_annotation(x=line, y=1.02, yref="paper", text=f"waste line {line:.0f}%", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(color=BAD, size=11))
    st.plotly_chart(layout(fig, 330, legend=False).update_layout(margin=dict(t=40)).update_xaxes(title="night power as % of weekday daytime power", range=[0, 120]),
                    width="stretch")
    st.caption("Compared with 92 college classroom buildings on 8 campuses (BDG2, 2016): typical = their median, "
               "waste line = worse than 90% of them. Red = classroom building over the waste line; blue = other classrooms; "
               "grey = other building types (labs, offices, dorms run at night for good reasons). Night = 22:00-06:00, day = weekdays 09:00-17:00.")
    t = nr[["building", "use", "day_kw", "night_kw", "ratio", "excess_kwh", "excess_inr"]].sort_values("excess_kwh", ascending=False)
    t.columns = ["Building", "Use", "Day kW", "Night kW", "Night / day", "Extra kWh (28 d)", "Extra ₹ (28 d)"]
    st.dataframe(t.style.format({"Day kW": "{:.0f}", "Night kW": "{:.0f}", "Night / day": "{:.0%}", "Extra kWh (28 d)": "{:,.0f}",
                                 "Extra ₹ (28 d)": "₹{:,.0f}"}), hide_index=True, width="stretch")


def alerts_page():
    st.markdown("## Alerts")
    c = st.columns([1, 1, 2])
    pr = c[0].multiselect("Priority", ["High", "Medium", "Low"], ["High", "Medium"])
    stt = c[1].multiselect("Status", ["open", "acknowledged", "resolved"], ["open", "acknowledged"])
    recent = c[0].checkbox("Only the last 14 days", value=True)
    a = AL[AL.priority.isin(pr) & AL.status.isin(stt)].copy()
    if recent:
        a = a[a.end_ts >= now - pd.Timedelta(days=14)]
    c[2].markdown(f'<p class="note" style="margin-top:2rem">{len(a)} shown · {len(AL)} total. Priority compares the extra energy with '
                  f'a normal day of that building: High ≥ 10%, Medium ≥ 3%. Alerts less than a day apart are merged.</p>',
                  unsafe_allow_html=True)
    if a.empty:
        st.info("No alerts match. Move the clock forward, or add a test fault from the sidebar.")
        return
    a["Where"] = np.where(a.campus_wide, "All buildings", a.building)
    a["Duration"] = np.where(a.kind == "Level change", "14 days", a.hours.astype(str) + " h")
    t = a[["id", "priority", "kind", "Where", "start_ts", "Duration", "peak_ratio", "excess_kwh", "inr", "status"]].copy()
    t.columns = ["#", "Priority", "Type", "Building", "Start", "Unusual hours", "x normal", "Extra kWh", "Extra ₹", "Status"]
    sel = st.dataframe(t.style.format({"x normal": "{:.2f}", "Extra kWh": "{:,.0f}", "Extra ₹": "₹{:,.0f}",
                                       "Start": lambda d: f"{d:%d %b %H:%M}"}, na_rep="-"),
                       hide_index=True, width="stretch", height=280, on_select="rerun", selection_mode="single-row")
    rows = sel.selection.rows if sel and sel.selection else []
    al = a.iloc[rows[0]] if rows else a.iloc[0]
    st.markdown(f"#### Alert #{al.id} · {al.building} · {al.kind} {tag(al.priority)}"
                + (" · <i>test fault</i>" if al.test_fault else ""), unsafe_allow_html=True)
    left, right = st.columns([3, 2])
    with left:
        s, e = al.start_ts - pd.Timedelta(hours=24), min(al.end_ts + pd.Timedelta(hours=24), now)
        r = db.readings(con, site, s, e)
        if al.kind == "Campus-wide":
            r = r.groupby("ts")[["kwh", "normal"]].sum()
        else:
            r = r[r.building == al.building].set_index("ts")
        fig = go.Figure()
        fig.add_vrect(x0=al.start_ts, x1=al.end_ts + pd.Timedelta(minutes=59), fillcolor="rgba(192,57,43,0.10)", line_width=0)
        fig.add_trace(go.Scatter(x=r.index, y=r.normal, name="Normal", line=dict(color=MUTED, width=1.4)))
        fig.add_trace(go.Scatter(x=r.index, y=r.kwh, name="Actual", line=dict(color=BRAND, width=2)))
        st.plotly_chart(layout(fig, 300).update_yaxes(title="kWh"), width="stretch")
    with right:
        key = f"exp_{site}_{al.id}"
        if st.button("Explain this alert with AI", type="primary"):
            F = A.facts(con, site)
            F["selected_alert"] = A.alert_fact(al)
            with st.spinner("Thinking..."):
                st.session_state[key] = A.ask(A.explain_alert_question(F["selected_alert"]), F)
        if key in st.session_state:
            txt, src = st.session_state[key]
            st.markdown(f'<div class="card">{txt}</div>', unsafe_allow_html=True)
            st.caption(src)
        note = st.text_input("Note (what was found)", value=al.note or "", key=f"note_{al.id}")
        b1, b2, b3 = st.columns(3)
        if b1.button("Acknowledge"):
            db.set_status(con, al.id, "acknowledged", note); st.rerun()
        if b2.button("Resolve"):
            db.set_status(con, al.id, "resolved", note); st.rerun()
        if b3.button("Re-open"):
            db.set_status(con, al.id, "open", note); st.rerun()


def forecast_page():
    st.markdown("## Forecast")
    st.markdown('<p class="note">Day-ahead forecast for every building, with an 80% range. The model is retrained at the start of '
                'each month using only data before that month.</p>', unsafe_allow_html=True)
    opts = ["Campus"] + bt.building.tolist()
    b = st.selectbox("Building", opts)
    f = db.forecasts(con, site, now - pd.Timedelta(days=7), now + pd.Timedelta(hours=48))
    f = f[f.building == b].set_index("ts")
    w = db.wide(con, site, now - pd.Timedelta(days=7), now)
    act = w.sum(axis=1) if b == "Campus" else w[b]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.index, y=f.high, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.index, y=f.low, fill="tonexty", fillcolor="rgba(217,130,43,0.18)", line=dict(width=0), name="80% range"))
    fig.add_trace(go.Scatter(x=f.index, y=f.forecast, name="Forecast", line=dict(color=ACCENT, width=1.8)))
    fig.add_trace(go.Scatter(x=act.index, y=act.values, name="Actual", line=dict(color=BRAND, width=2)))
    fig.add_vline(x=now, line=dict(color=MUTED, dash="dash"), annotation_text="now", annotation_position="top")
    st.plotly_chart(layout(fig, 380).update_yaxes(title="kWh per hour"), width="stretch")

    past = f.loc[f.index <= now].join(act.rename("actual"), how="inner")
    c = st.columns(4)
    if len(past):
        nz = past.actual >= 1
        c[0].metric("Error last 7 days (MAPE)", f"{(abs(past.actual - past.forecast) / past.actual)[nz].mean()*100:.1f}%")
        c[1].metric("Inside 80% range", f"{((past.actual >= past.low) & (past.actual <= past.high)).mean()*100:.0f}% of hours")
    t = A.forecast_tomorrow(con, site)
    if t:
        tot = t["campus_total_kwh"] if b == "Campus" else t["by_building_kwh"].get(b)
        c[2].metric(f"Next day ({t['weekday'][:3]} {pd.Timestamp(t['date']):%d %b})", f"{tot:,.0f} kWh")
        c[3].metric("Busiest hour (campus)", t["busiest_hour"])
        st.markdown(f"#### Next day ({t['weekday']} {pd.Timestamp(t['date']):%d %b}), by building")
        day0 = pd.Timestamp(t["date"])
        ff = db.forecasts(con, site, day0 - pd.Timedelta(hours=1), day0 + pd.Timedelta(hours=23))
        g = ff.groupby("building").agg(low=("low", "sum"), fc=("forecast", "sum"), high=("high", "sum")).reset_index()
        g["cost"] = g.fc * core.TARIFF_INR
        g = g.sort_values("fc", ascending=False)
        g.columns = ["Building", "Low (kWh)", "Forecast (kWh)", "High (kWh)", "Cost (₹)"]
        st.dataframe(g.style.format({"Low (kWh)": "{:,.0f}", "Forecast (kWh)": "{:,.0f}", "High (kWh)": "{:,.0f}", "Cost (₹)": "₹{:,.0f}"}),
                     hide_index=True, width="stretch")
        st.caption("Low/High are the 80% range for each hour, added up over the day (so the day range is a wide, safe range).")


def assistant_page():
    st.markdown("## AI Assistant")
    m = A.mode()
    if m != "offline":
        st.markdown(f'<p class="note">AI: {" then ".join(p.title() for p in A.providers())}, with offline templates as the last backup. '
                    'It only explains the numbers the system computed - it does not see raw data or make up numbers.</p>',
                    unsafe_allow_html=True)
    else:
        st.warning("Offline mode: no AI key is set (GROQ_API_KEY or GEMINI_API_KEY), so answers come from fixed templates "
                   "using the same computed facts. See README to add a free key.")
    key = "chat_" + site
    hist = st.session_state.setdefault(key, [])
    sug = ["Give me a summary of this week", "Why is the top alert happening?", "What will tomorrow look like?",
           "Where can we save the most energy?"]
    cols = st.columns(len(sug))
    q = None
    for c, s in zip(cols, sug):
        if c.button(s, width="stretch"):
            q = s
    for h in hist:
        with st.chat_message(h["role"]):
            st.markdown(h["text"])
            if h.get("src"):
                st.caption(h["src"])
    q = st.chat_input("Ask about energy use, alerts or the forecast") or q
    if q:
        F = A.facts(con, site)
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                ans, src = A.ask(q, F, hist)
            st.markdown(ans)
            st.caption(src)
        hist += [dict(role="user", text=q), dict(role="assistant", text=ans, src=src)]
    with st.expander("Facts the assistant is given (for checking)"):
        st.json(A.facts(con, site), expanded=False)


def quality_page():
    st.markdown("## Data quality")
    st.markdown('<p class="note">Checks run when meter data is loaded, before any chart or model uses it.</p>', unsafe_allow_html=True)
    raw, _ = core.load_site(site)
    au = core.audit(raw)
    au.columns = ["Building", "Hours", "Missing", "Exactly 0 kWh", "Hours stuck (5+ h same value)", "Negative"]
    st.dataframe(au, hide_index=True, width="stretch")
    q = db.quality(con, site)
    st.markdown("#### Actions taken")
    st.dataframe(q if len(q) else pd.DataFrame({"check": ["-"], "building": ["-"], "action": ["No problems needed fixing"]}),
                 hide_index=True, width="stretch")
    st.markdown("""
| Check | Rule | Action |
|---|---|---|
| Missing hours | gap of up to 3 hours | filled by straight-line interpolation |
| False zeros | more than 5% of a meter's readings are exactly 0 kWh | meter rejected |
| Stuck meter | same value 6+ hours, or 0 kWh for 3+ hours | "Meter stuck" alert |
| Site-wide dips | all meters together below half of their 24 h median | flagged as data/supply problem, not waste |
| Negative values | below 0 kWh | set to missing |
""")


def accuracy_page():
    st.markdown("## Model accuracy")
    st.markdown('<p class="note">Every setting was chosen on 2016 data. The tests below use data the system never saw: '
                'a new year (2017) and a second campus in another country (Wolf, Ireland).</p>', unsafe_allow_html=True)
    v = json.load(open(os.path.join(core.DATA, "validation.json")))
    st.markdown("#### Forecast (day-ahead, every building, 2017, model retrained each month)")
    rows = []
    for s_ in ["Fox", "Wolf"]:
        for b, m in v[s_]["forecast"].items():
            rows.append([s_, b, m["mape"], m["cvrmse"], m["coverage80"], m["naive_cvrmse"], (1 - m["cvrmse"] / m["naive_cvrmse"]) * 100])
    t = pd.DataFrame(rows, columns=["Campus", "Building", "MAPE %", "CV(RMSE) %", "Inside 80% range %", "Naive CV(RMSE) %",
                                    "Error cut vs naive %"])
    st.dataframe(t.style.format({c: "{:.1f}" for c in t.columns[2:]}), hide_index=True, width="stretch", height=300)
    st.caption("Naive = 'same hour last week'. CV(RMSE) is the ASHRAE Guideline 14 measure (30% or less hourly for a calibrated model). "
               "Fox-Delma switched in 2017 to a very sharp schedule (about 15 kWh at night, 300 kWh at midday) and closed for two weeks "
               "in June, so its hourly error is high; its daily totals are still within about 12% (median).")
    st.markdown("#### Fault detection (140 test faults added to each campus's real 2017 data)")
    names = [("final_rule", "Final rule (used in the app)"), ("first_review_rule", "Rule from first review"),
             ("xgb_own_campus", "XGBoost (trained on this campus)"), ("xgb_trained_on_fox", "XGBoost (trained on Fox only)")]
    rows = []
    for s_ in ["Fox", "Wolf"]:
        for k, lab in names:
            if k in v[s_]:
                x = v[s_][k]
                rows.append([s_, lab, x["faults_caught"], x["faults_total"], x["alert_precision"], x["alerts_per_building_week"],
                             x["precision"], x["recall"], x["f1"], x.get("auc")])
    t = pd.DataFrame(rows, columns=["Campus", "Method", "Faults caught", "of", "Alerts that were real test faults",
                                    "Alerts / building / week", "Hourly precision", "Hourly recall", "Hourly F1", "AUC"])
    st.dataframe(t.style.format({"Alerts that were real test faults": "{:.0%}", "Alerts / building / week": "{:.2f}",
                                 "Hourly precision": "{:.2f}", "Hourly recall": "{:.2f}", "Hourly F1": "{:.2f}", "AUC": "{:.3f}"}),
                 hide_index=True, width="stretch")
    st.caption("Alerts less than a day apart count as one alert, as in the app. An alert that is not on a test fault is counted as "
               "wrong even if the real data had something unusual there, so these numbers are a lower bound. "
               "The final rule was chosen because it is as good as XGBoost and every alert can be explained in one sentence.")
    bm = v["benchmark"]
    st.markdown("#### Night-waste benchmark")
    st.markdown(f"{bm['n']} college classroom buildings on {bm['sites']} campuses (BDG2, 2016): typical night/day ratio "
                f"**{bm['median']:.0%}**, waste line (worse than 90% of them) **{bm['p90']:.0%}**.")


{"Overview": overview, "Buildings": buildings_page, "Alerts": alerts_page, "Forecast": forecast_page,
 "AI Assistant": assistant_page, "Data quality": quality_page, "Model accuracy": accuracy_page}[page]()
