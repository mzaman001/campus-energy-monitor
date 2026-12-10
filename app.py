"""
Campus Energy Monitor - Streamlit app
Run:  streamlit run app.py
"""
import html
import json
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cem import core, db, assistant as A

APP_VERSION = "10 Dec 2026 (v6)"
st.set_page_config(page_title="Campus Energy Monitor", page_icon=":material/bolt:", layout="wide",
                   initial_sidebar_state="auto")

# Colours. Chart series pass a colour-blind check (blue/orange); text colours meet WCAG AA (4.5:1) on white.
INK, MUTED, BORDER, SURFACE = "#101828", "#475467", "#D0D5DD", "#FFFFFF"
BRAND = "#156082"                      # buttons, links, headings accents (same as the presentation)
ACTUAL, FORECAST, NORMAL = "#1B6FA8", "#C8631A", "#667085"
CRIT, WARN, GOOD = "#B42318", "#B54708", "#067647"
SITES = {"Fox": "Campus A · Fox (USA)", "Wolf": "Campus B · Wolf (Ireland)"}
PRIORITY = {"High": ("▲", "High"), "Medium": ("●", "Medium"), "Low": ("▽", "Low")}
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}

st.markdown("""
<style>
  .block-container {padding-top: 3.2rem; padding-bottom: 4rem; max-width: 1280px;}
  /* panels: bordered containers become white cards */
  div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {background:#FFFFFF;}
  div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px !important; box-shadow: 0 1px 2px rgba(16,24,40,0.05);}
  div[data-testid="stTabs"] button[role="tab"] p {font-size:0.95rem; font-weight:550;}
  section[data-testid="stSidebar"] hr {margin: 0.8rem 0;}
  section[data-testid="stSidebar"] .note {font-size: 0.85rem;}
  h1, h2, h3, h4 {letter-spacing: -0.015em; color: #101828;}
  p, li {line-height: 1.55;}
  /* visible keyboard focus everywhere */
  :focus-visible {outline: 3px solid #156082 !important; outline-offset: 2px !important; border-radius: 6px;}
  /* page header */
  .ph {display:flex; flex-wrap:wrap; align-items:flex-end; justify-content:space-between; gap:10px 24px; margin-bottom:18px;}
  .ph h1 {font-size: 2rem; font-weight: 700; margin: 0; padding: 0;}
  .ph .sub {color:#475467; font-size: 0.98rem; margin: 6px 0 0 0; max-width: 62ch;}
  .chips {display:flex; flex-wrap:wrap; gap:8px;}
  .chip {display:inline-flex; align-items:center; gap:6px; background:#FFFFFF; border:1px solid #D0D5DD; border-radius:999px;
         padding:4px 12px; font-size:0.86rem; color:#344054; white-space:nowrap;}
  .chip b {color:#101828; font-weight:600;}
  /* KPI cards */
  .kpis {display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:14px; margin: 0 0 24px;}
  .kpi {background:#FFFFFF; border:1px solid #E4E7EC; border-radius:14px; padding:16px 18px; min-width:0;
        box-shadow: 0 1px 2px rgba(16,24,40,0.05);}
  .kpi .l {color:#475467; font-size:0.85rem; font-weight:500; margin:0;}
  .kpi .v {color:#101828; font-size:1.5rem; white-space:nowrap; font-weight:700; line-height:1.2; margin:4px 0 2px; overflow-wrap:anywhere;}
  .kpi .s {font-size:0.85rem; color:#475467; margin:0;}
  .kpi .s.bad {color:#B42318;} .kpi .s.good {color:#067647;}
  /* cards and badges */
  .card {background:#FFFFFF; border:1px solid #E4E7EC; border-radius:12px; padding:12px 14px; margin-bottom:10px;}
  .card h4 {font-size:0.98rem; margin:0 0 6px 0; padding:0; display:flex; gap:8px; align-items:baseline;}
  .card h4 .n {display:inline-flex; align-items:center; justify-content:center; min-width:22px; height:22px; border-radius:999px;
               background:#E6F1F7; color:#0E4A66; font-size:0.78rem; font-weight:700;}
  .card .hint {color:#475467; font-size:0.85rem; margin-top:4px;}
  .card p {margin:0; color:#344054; font-size:0.92rem;}
  .card .money {color:#156082; font-weight:600;}
  .badge {display:inline-flex; align-items:center; gap:5px; border-radius:999px; padding:2px 10px; font-size:0.8rem;
          font-weight:600; border:1px solid transparent; white-space:nowrap;}
  .b-High {background:#FEE4E2; color:#912018; border-color:#FDA29B;}
  .b-Medium {background:#FEF0C7; color:#93370D; border-color:#FEC84B;}
  .b-Low {background:#F2F4F7; color:#344054; border-color:#D0D5DD;}
  .b-info {background:#E6F1F7; color:#0E4A66; border-color:#A9CCE0;}
  .note {color:#475467; font-size:0.9rem;}
  .section {font-size:1.08rem; font-weight:650; margin: 2px 0 2px; color:#101828;}
  .section-sub {color:#475467; font-size:0.87rem; margin:0 0 8px;}
  .status {display:inline-flex; align-items:center; gap:8px; color:#475467; font-size:0.86rem; background:#FFFFFF;
           border:1px solid #E4E7EC; border-radius:999px; padding:5px 12px; white-space:nowrap;}
  .status .dot {width:8px; height:8px; border-radius:50%; background:#067647;}
  .side-now {font-size:0.9rem; color:#344054; margin:0 0 8px;}
  .side-now b {color:#101828;}
  .answer {background:#FFFFFF; border:1px solid #D0D5DD; border-left:4px solid #156082; border-radius:10px; padding:12px 14px;}
  div[data-testid="stExpander"] details summary p {font-weight:500;}
  @media (max-width: 640px) {
    .ph h1 {font-size: 1.55rem;}
    .kpis {grid-template-columns: repeat(2, minmax(0, 1fr)); gap:10px;}
    .kpi {padding:12px 14px;}
    .kpi .v {font-size: 1.25rem; white-space: normal;}
    .block-container {padding-left: 1rem; padding-right: 1rem;}
  }
</style>""", unsafe_allow_html=True)


@st.cache_resource
def connection():
    if not os.path.exists(db.DB_PATH):
        st.error("Database not found. Run:  python scripts/build_db.py")
        st.stop()
    return db.connect()


con = connection()


# ------------------------------------------------------------------ helpers
def esc(x) -> str:
    return html.escape(str(x))


def layout(fig, h=340, legend=True):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=36 if legend else 12, b=8), plot_bgcolor=SURFACE, paper_bgcolor=SURFACE,
                      font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK), hovermode="x unified",
                      hoverlabel=dict(bgcolor="#FFFFFF", font_size=13), showlegend=legend,
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(size=13)))
    fig.update_xaxes(showgrid=True, gridcolor="#EAECF0", linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor="#EAECF0", linecolor=BORDER, rangemode="tozero", tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED, size=12))
    return fig


def chart(fig, table: pd.DataFrame | None = None, table_label: str = "Show the numbers as a table"):
    """Every chart comes with its numbers as a table (for screen readers and for checking)."""
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    if table is not None:
        with st.expander(table_label):
            st.dataframe(table, hide_index=True, width="stretch")


def page_header(title: str, sub: str = ""):
    st.markdown(f"""<div class="ph"><div><h1>{esc(title)}</h1>{f'<p class="sub">{esc(sub)}</p>' if sub else ''}</div>
      <span class="status" aria-label="Campus and system time"><span class="dot" aria-hidden="true"></span>
        {esc(SITES[site])} · {now:%a %d %b %Y, %H:%M}</span></div>""", unsafe_allow_html=True)


def kpi_cards(items):
    """items: (label, value, sub, tone) with tone in {'', 'bad', 'good'}."""
    cells = "".join(f'<div class="kpi" role="group" aria-label="{esc(l)}"><p class="l">{esc(l)}</p><p class="v">{esc(v)}</p>'
                    f'<p class="s {t}">{esc(s)}</p></div>' for l, v, s, t in items)
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def badge(priority: str) -> str:
    icon, word = PRIORITY.get(priority, ("", priority))
    return f'<span class="badge b-{esc(priority)}"><span aria-hidden="true">{icon}</span>{esc(word)} priority</span>'


def section(title: str, sub: str = ""):
    st.markdown(f'<p class="section" role="heading" aria-level="2">{esc(title)}</p>'
                + (f'<p class="section-sub">{esc(sub)}</p>' if sub else ""), unsafe_allow_html=True)


def change_text(pct: float, more_is_bad=True):
    arrow = "↑" if pct > 0 else "↓" if pct < 0 else "→"
    word = "more" if pct > 0 else "less" if pct < 0 else "same"
    tone = ("bad" if more_is_bad else "good") if pct > 0.5 else (("good" if more_is_bad else "bad") if pct < -0.5 else "")
    return f"{arrow} {abs(pct):.1f}% {word} than the week before", tone


# ------------------------------------------------------------------ sidebar (campus + replay clock)
st.logo(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.svg"), size="large")
with st.sidebar:
    site = st.selectbox("Campus", list(SITES), format_func=SITES.get,
                        help="Two real campuses from the Building Data Genome Project 2.")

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
    page_header("Overview", f"How the {len(bt)} buildings used energy over the last 7 days, and what to do about it.")
    w = db.wide(con, site, now - pd.Timedelta(days=14), now)
    last, prev = w.loc[now - pd.Timedelta(days=7):], w.loc[:now - pd.Timedelta(days=7)]
    k, kp = core.kpis(last), core.kpis(prev)
    act = action_alerts()
    ch, tone = change_text((k["total_kwh"] / kp["total_kwh"] - 1) * 100)
    kpi_cards([("Energy used (7 days)", f"{k['total_kwh']/1000:,.1f} MWh", ch, tone),
               ("Cost (7 days)", A.inr(k["cost_inr"]), f"at ₹{core.TARIFF_INR:.0f} per kWh (assumed)", ""),
               ("Peak demand", f"{k['peak_kw']:,.0f} kW", f"on {k['peak_time']:%a %d %b, %H:%M}", ""),
               ("Used at night", f"{k['offhours_share']*100:.1f}%", "of the week's energy (22:00–06:00)", ""),
               ("Fault alerts to act on", f"{len(act)}", (f"{int((act.priority == 'High').sum())} high priority" if len(act) else "none yet · night waste is separate"),
                "bad" if (act.priority == "High").any() else "")])

    left, right = st.columns([2, 1], gap="medium")
    with left, st.container(border=True):
        tab1, tab2 = st.tabs(["Campus use", "Daily pattern"])
    with tab1:
        section("Campus electricity use", "Last 7 days and the next 24 hours, with an 80% forecast range")
        tot = last.sum(axis=1)
        f = db.forecasts(con, site, now - pd.Timedelta(days=7), now + pd.Timedelta(hours=24))
        fc = f[f.building == "Campus"].set_index("ts")
        fut = fc.loc[fc.index > now]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fut.index, y=fut.high, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut.index, y=fut.low, fill="tonexty", fillcolor="rgba(200,99,26,0.16)", line=dict(width=0),
                                 name="80% range", hovertemplate="%{y:,.0f} kWh"))
        fig.add_trace(go.Scatter(x=fc.index, y=fc.forecast, name="Forecast", line=dict(color=FORECAST, width=2, dash="dash"),
                                 hovertemplate="%{y:,.0f} kWh"))
        fig.add_trace(go.Scatter(x=tot.index, y=tot.values, name="Actual", line=dict(color=ACTUAL, width=2.2),
                                 hovertemplate="%{y:,.0f} kWh"))
        fig.add_vline(x=now, line=dict(color=NORMAL, width=1, dash="dot"))
        fig.add_annotation(x=now, y=1, yref="paper", text="now", showarrow=False, xanchor="left", yanchor="top",
                           font=dict(color=MUTED, size=12), xshift=4)
        tbl = pd.DataFrame({"Hour": fc.index.strftime("%a %d %b %H:%M"), "Actual kWh": tot.reindex(fc.index).round().values,
                            "Forecast kWh": fc.forecast.round().values, "Low kWh": fc.low.round().values,
                            "High kWh": fc.high.round().values})
        chart(layout(fig, 340).update_yaxes(title="kWh per hour"), tbl)
    with tab2:
        section("When each building uses power", "Average by hour of day, last 28 days · each row scaled to its own busiest hour")
        w28 = db.wide(con, site, now - pd.Timedelta(days=28), now)
        hm = w28.groupby(w28.index.hour).mean().T
        hm_share = hm.div(hm.max(axis=1), axis=0)
        fig = go.Figure(go.Heatmap(z=hm_share.values, x=list(hm_share.columns), y=hm_share.index, zmin=0, zmax=1,
                                   colorscale=[[0, "#F2F7FB"], [0.5, "#5B9BC8"], [1, "#0B3B5C"]], xgap=1, ygap=1,
                                   colorbar=dict(title=dict(text="share of<br>own peak", font=dict(size=12)), tickformat=".0%"),
                                   customdata=hm.values, hovertemplate="%{y}, %{x}:00: %{customdata:,.0f} kWh (%{z:.0%} of its peak)<extra></extra>"))
        t = hm.round(0).reset_index().rename(columns={"index": "Building"})
        t.columns = ["Building"] + [f"{h:02d}:00" for h in hm.columns]
        chart(layout(fig, 320, legend=False).update_xaxes(title="hour of day", showgrid=False, dtick=3).update_yaxes(showgrid=False), t,
              "Show average kWh by hour as a table")
        st.caption("Dark cells at night mean the building does not switch down when it is empty.")
    with right, st.container(border=True):
        section("What to do first", "Night waste and fault alerts, ranked by the energy that can be saved")
        nr = core.night_ratios(db.wide(con, site, now - pd.Timedelta(days=28), now), uses)
        recs = []
        for r in nr[nr.waste_flag].sort_values("excess_kwh", ascending=False).itertuples():
            recs.append(("High", "Night waste", r.building, r.excess_kwh,
                         f"Night use is {r.ratio:.0%} of daytime (typical classroom: {r.peer_ratio:.0%}).",
                         "Check the HVAC and lighting schedule."))
        for r in act.head(4).itertuples():
            if r.kind == "Level change":
                txt = (f"Last 14 days {abs(r.peak_ratio-1):.0%} {'higher' if r.peak_ratio > 1 else 'lower'} than the 8 weeks before.")
                hint = "Ask the building manager what changed."
            elif r.kind == "Meter stuck":
                txt = f"Same reading for {r.hours} h from {r.start_ts:%a %d %b %H:%M}."
                hint = "Ask the metering team to check the meter."
            else:
                why = "many buildings at once" if r.campus_wide else f"up to {r.peak_ratio:.1f}× normal"
                txt = f"{r.start_ts:%a %d %b %H:%M} · {r.hours} h · {why}."
                hint = "Likely an event or schedule." if r.campus_wide else "Open it on the Alerts page."
            recs.append((r.priority, r.kind, "All buildings" if r.campus_wide else r.building, r.excess_kwh, txt, hint))
        if not recs:
            st.success("Nothing needs action right now.", icon=":material/check_circle:")
        def card(i, pri, kind, b, kwh, txt, hint):
            money = f'<span class="money">{kwh:,.0f} kWh ≈ {esc(A.inr(kwh * core.TARIFF_INR))}</span>' if kwh else ""
            st.markdown(f'<div class="card"><h4><span class="n">{i}</span>{esc(b)} · {esc(kind)}</h4>'
                        f'<p style="margin:0 0 6px">{badge(pri)} {money}</p><p>{esc(txt)}</p>'
                        f'<p class="hint">{esc(hint)}</p></div>', unsafe_allow_html=True)
        for i, rec in enumerate(recs[:3], 1):
            card(i, *rec)
        if len(recs) > 3:
            with st.expander(f"Show {min(len(recs), 5) - 3} more"):
                for i, rec in enumerate(recs[3:5], 4):
                    card(i, *rec)
        if recs:
            st.caption("Night-waste savings are for the last 28 days.")



def buildings_page():
    page_header("Buildings", "Compare one building with its own normal, or see which buildings stay on at night.")
    tab1, tab2 = st.tabs(["One building", "Night use, all buildings"])
    with tab1:
        _building_detail()
    with tab2:
        _night_use()


def _building_detail():
    c1, c2 = st.columns([2, 1], gap="medium")
    b = c1.selectbox("Building", bt.building, format_func=lambda x: f"{x} — {uses[x]}")
    days = c2.select_slider("Period", [3, 7, 14, 28], value=7, format_func=lambda d: f"last {d} days")
    r = db.readings(con, site, now - pd.Timedelta(days=days), now)
    r = r[r.building == b].set_index("ts")
    fl = db.alerts(con, site)
    hi = r[r.kwh > core.RULE_K * r.normal]
    hours_flagged = set()
    for a_ in fl[(fl.building == b) & (fl.kind == "High use")].itertuples():
        hours_flagged |= set(r.loc[a_.start_ts:a_.end_ts].index)
    hi = hi[hi.index.isin(hours_flagged)]
    box = st.container(border=True)
    with box:
        h1, h2 = st.columns([5, 1], vertical_alignment="center")
        with h1:
            section(f"{b}: actual vs normal use", f"Hourly kWh, last {days} days")
        with h2.popover("How it works", icon=":material/help:", width="stretch"):
            st.markdown(f"**Normal** = median of the same hour and day type (weekday/weekend) over the last 2 weeks, "
                        f"or the last 8 weeks if higher.\n\n**A fault alert** needs use above {core.RULE_K}× normal for 2+ hours "
                        f"in a row, or above {core.SPIKE_K}× for one hour, and at least {core.MIN_EXCESS:.0%} of the building's "
                        f"average hour extra.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.index, y=r.normal * core.RULE_K, name=f"Alert line ({core.RULE_K}× normal)",
                             line=dict(color=CRIT, width=1.2, dash="dot"), hovertemplate="%{y:,.0f} kWh"))
    fig.add_trace(go.Scatter(x=r.index, y=r.normal, name="Normal", line=dict(color=NORMAL, width=1.6, dash="dash"),
                             hovertemplate="%{y:,.0f} kWh"))
    fig.add_trace(go.Scatter(x=r.index, y=r.kwh, name="Actual", line=dict(color=ACTUAL, width=2.2), hovertemplate="%{y:,.0f} kWh"))
    fig.add_trace(go.Scatter(x=hi.index, y=hi.kwh, mode="markers", name="Hour in a fault alert",
                             marker=dict(color=CRIT, size=9, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
                             hovertemplate="%{y:,.0f} kWh"))
    tbl = pd.DataFrame({"Hour": r.index.strftime("%a %d %b %H:%M"), "Actual kWh": r.kwh.round(1).values,
                        "Normal kWh": r.normal.round(1).values, "In a fault alert": np.where(r.index.isin(hi.index), "yes", "")})
    with box:
        chart(layout(fig, 360).update_yaxes(title="kWh per hour"), tbl)


def _night_use():
    with st.container(border=True):
        section("Night use compared with daytime", "Last 28 days · night = 22:00–06:00, day = weekdays 09:00–17:00")
        nr = core.night_ratios(db.wide(con, site, now - pd.Timedelta(days=28), now), uses).sort_values("ratio")
        labels = [f"{bb}  ⚠" if f else bb for bb, f in zip(nr.building, nr.waste_flag)]
        col = [CRIT if f else (ACTUAL if u == "College Classroom" else "#98A2B3") for f, u in zip(nr.waste_flag, nr.use)]
        fig = go.Figure(go.Bar(x=nr.ratio * 100, y=labels, orientation="h", marker_color=col, marker_line_width=0,
                               text=[f"{v:.0f}%" for v in nr.ratio * 100], textposition="outside", textfont=dict(color=INK),
                               customdata=nr.use, hovertemplate="%{y} (%{customdata}): night = %{x:.0f}% of day<extra></extra>"))
        med, line = nr.peer_ratio.iloc[0] * 100, nr.waste_line.iloc[0] * 100
        fig.add_vline(x=med, line=dict(color=GOOD, dash="dash", width=1.5))
        fig.add_vline(x=line, line=dict(color=CRIT, dash="dot", width=1.5))
        fig.add_annotation(x=med, y=1.02, yref="paper", text=f"typical classroom {med:.0f}%", showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(color=GOOD, size=12))
        fig.add_annotation(x=line, y=1.02, yref="paper", text=f"waste line {line:.0f}%", showarrow=False, xanchor="left",
                           yanchor="bottom", font=dict(color=CRIT, size=12))
        t = nr[["building", "use", "day_kw", "night_kw", "ratio", "excess_kwh", "excess_inr"]].sort_values("excess_kwh", ascending=False)
        t.columns = ["Building", "Use", "Day kW", "Night kW", "Night / day", "Extra kWh (28 days)", "Extra ₹ (28 days)"]
        st.plotly_chart(layout(fig, 340, legend=False).update_layout(margin=dict(t=40))
                        .update_xaxes(title="night power as % of weekday daytime power", range=[0, 120]).update_yaxes(showgrid=False),
                        width="stretch", config=PLOT_CONFIG)
        st.caption("⚠ and red = classroom building over the waste line (worse than 90% of 92 classroom buildings on 8 campuses). "
                   "Blue = other classrooms. Grey = labs, offices, libraries and dorms, which have good reasons to run at night.")
        with st.expander("Show the numbers as a table"):
            st.dataframe(t.style.format({"Day kW": "{:.0f}", "Night kW": "{:.0f}", "Night / day": "{:.0%}",
                                         "Extra kWh (28 days)": "{:,.0f}", "Extra ₹ (28 days)": "₹{:,.0f}"}),
                         hide_index=True, width="stretch")


def alerts_page():
    page_header("Alerts", "Unusual use found as readings arrive. Pick one to see it, explain it and note what was done.")
    c = st.columns([1.2, 1.4, 1])
    pr = c[0].multiselect("Priority", ["High", "Medium", "Low"], ["High", "Medium"],
                          help="Extra energy compared with a normal day of that building: High ≥ 10%, Medium ≥ 3%.")
    stt = c[1].multiselect("Status", ["open", "acknowledged", "resolved"], ["open", "acknowledged"],
                           format_func=str.capitalize)
    period = c[2].selectbox("Period", ["Last 14 days", "All"], help="Alerts that were still happening in this period")
    a = AL[AL.priority.isin(pr) & AL.status.isin(stt)].copy()
    if period != "All":
        a = a[a.end_ts >= now - pd.Timedelta(days=14)]

    if a.empty:
        st.info("No alerts match these filters. Move the replay clock forward, or add a test fault from the sidebar.",
                icon=":material/info:")
        return
    a["Where"] = np.where(a.campus_wide, "All buildings", a.building)
    a["Duration"] = np.where(a.kind == "Level change", "14 days", a.hours.astype(str) + " h")
    a["Pri"] = a.priority.map(lambda p: f"{PRIORITY[p][0]} {p}")
    t = a[["id", "Pri", "kind", "Where", "start_ts", "Duration", "peak_ratio", "excess_kwh", "inr", "status"]].copy()
    t["status"] = t.status.str.capitalize()
    t.columns = ["#", "Priority", "Type", "Building", "Start", "Unusual hours", "× normal", "Extra kWh", "Extra ₹", "Status"]
    st.caption(f"{len(a)} of {len(AL)} alerts · tick the box at the left of a row to open it")
    sel = st.dataframe(t.style.format({"× normal": "{:.2f}", "Extra kWh": "{:,.0f}", "Extra ₹": "₹{:,.0f}",
                                       "Start": lambda d: f"{d:%d %b %H:%M}"}, na_rep="–"),
                       hide_index=True, width="stretch", height=min(320, 38 + 35 * len(t)), on_select="rerun",
                       selection_mode="single-row", key=f"alerts_{site}")
    rows = sel.selection.rows if sel and sel.selection else []
    al = a.iloc[rows[0]] if rows else a.iloc[0]
    with st.container(border=True):
        where = "All buildings" if al.campus_wide else al.building
        st.markdown(f'<h3 style="margin:0 0 6px;font-size:1.25rem">Alert #{al.id} · {esc(where)} · {esc(al.kind)}</h3>'
                    f'<p style="margin:0 0 10px">{badge(al.priority)} '
                    f'<span class="badge b-info">{esc(al.status.capitalize())}</span>'
                    + (' <span class="badge b-Low">Test fault (demo)</span>' if al.test_fault else "")
                    + f' <span class="note">{al.start_ts:%a %d %b %H:%M} – {al.end_ts:%a %d %b %H:%M} · '
                      f'{al.excess_kwh:,.0f} kWh extra ≈ {esc(A.inr(al.inr))}</span></p>', unsafe_allow_html=True)
        left, right = st.columns([3, 2], gap="large")
        with left:
            s, e = al.start_ts - pd.Timedelta(hours=24), min(al.end_ts + pd.Timedelta(hours=24), now)
            r = db.readings(con, site, s, e)
            if al.kind == "Campus-wide":
                r = r.groupby("ts")[["kwh", "normal"]].sum()
            else:
                r = r[r.building == al.building].set_index("ts")
            fig = go.Figure()
            fig.add_vrect(x0=al.start_ts, x1=al.end_ts + pd.Timedelta(minutes=59), fillcolor="rgba(180,35,24,0.10)", line_width=0)
            fig.add_trace(go.Scatter(x=r.index, y=r.normal, name="Normal", line=dict(color=NORMAL, width=1.6, dash="dash"),
                                     hovertemplate="%{y:,.0f} kWh"))
            fig.add_trace(go.Scatter(x=r.index, y=r.kwh, name="Actual", line=dict(color=ACTUAL, width=2.2),
                                     hovertemplate="%{y:,.0f} kWh"))
            tbl = pd.DataFrame({"Hour": r.index.strftime("%a %d %b %H:%M"), "Actual kWh": r.kwh.round(1).values,
                                "Normal kWh": r.normal.round(1).values})
            st.caption("Shaded = the alert period, with one day before and after for comparison.")
            chart(layout(fig, 300).update_yaxes(title="kWh per hour"), tbl)
        with right:
            key = f"exp_{site}_{al.id}"
            if st.button("Explain this alert", type="primary", icon=":material/auto_awesome:", width="stretch",
                         help="Plain-English explanation from the AI assistant, using only the computed facts"):
                F = A.facts(con, site)
                F["selected_alert"] = A.alert_fact(al)
                with st.spinner("Writing an explanation (up to 30 seconds)…"):
                    st.session_state[key] = A.ask(A.explain_alert_question(F["selected_alert"]), F)
            note = st.text_input("What was found or done", value=al.note or "", key=f"note_{site}_{al.id}",
                                 placeholder="e.g. AHU schedule left on; fixed by the night shift")
            if st.button("Acknowledge", icon=":material/visibility:", width="stretch", disabled=al.status == "acknowledged",
                         help="Someone is looking into it"):
                db.set_status(con, al.id, "acknowledged", note); st.toast(f"Alert #{al.id} acknowledged"); st.rerun()
            if st.button("Resolve", icon=":material/check:", width="stretch", disabled=al.status == "resolved",
                         help="The cause was found and fixed"):
                db.set_status(con, al.id, "resolved", note); st.toast(f"Alert #{al.id} resolved"); st.rerun()
            if al.status != "open" and st.button("Re-open", icon=":material/undo:", width="stretch"):
                db.set_status(con, al.id, "open", note); st.toast(f"Alert #{al.id} re-opened"); st.rerun()
        if key in st.session_state:
            txt, src = st.session_state[key]
            with st.container(border=True):
                st.markdown('<p class="section" style="margin:0">Explanation</p>', unsafe_allow_html=True)
                st.markdown(txt)
                st.caption(src)


def forecast_page():
    page_header("Forecast", "What each building is expected to use next, with an honest 80% range.")
    opts = ["Campus"] + bt.building.tolist()
    b = st.columns([1, 1])[0].selectbox("Building", opts, format_func=lambda x: "Whole campus" if x == "Campus" else f"{x} — {uses[x]}",
                     help="The model is retrained each month on past data only.")
    f = db.forecasts(con, site, now - pd.Timedelta(days=7), now + pd.Timedelta(hours=48))
    f = f[f.building == b].set_index("ts")
    w = db.wide(con, site, now - pd.Timedelta(days=7), now)
    act = w.sum(axis=1) if b == "Campus" else w[b]
    past = f.loc[f.index <= now].join(act.rename("actual"), how="inner")
    t = A.forecast_tomorrow(con, site)
    items = []
    if len(past):
        nz = past.actual >= 1
        items += [("Error, last 7 days", f"{(abs(past.actual - past.forecast) / past.actual)[nz].mean()*100:.1f}%",
                   "average difference from actual (MAPE)", ""),
                  ("Inside the 80% range", f"{((past.actual >= past.low) & (past.actual <= past.high)).mean()*100:.0f}%",
                   "of hours in the last 7 days", "")]
    if t:
        tot = t["campus_total_kwh"] if b == "Campus" else t["by_building_kwh"].get(b)
        day = f"{t['weekday']} {pd.Timestamp(t['date']):%d %b}"
        items += [(f"Forecast for {day}", f"{tot:,.0f} kWh", f"≈ {A.inr(tot * core.TARIFF_INR)}", ""),
                  ("Busiest hour (campus)", t["busiest_hour"], f"about {t['busiest_hour_kw']:,.0f} kW", "")]
    kpi_cards(items)
    box = st.container(border=True)
    box.markdown(f'<p class="section" role="heading" aria-level="2">{esc("Whole campus" if b == "Campus" else b)}: actual and '
                 f'forecast</p><p class="section-sub">Last 7 days and the next 48 hours</p>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.index, y=f.high, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.index, y=f.low, fill="tonexty", fillcolor="rgba(200,99,26,0.16)", line=dict(width=0),
                             name="80% range", hovertemplate="%{y:,.0f} kWh"))
    fig.add_trace(go.Scatter(x=f.index, y=f.forecast, name="Forecast", line=dict(color=FORECAST, width=2, dash="dash"),
                             hovertemplate="%{y:,.0f} kWh"))
    fig.add_trace(go.Scatter(x=act.index, y=act.values, name="Actual", line=dict(color=ACTUAL, width=2.2), hovertemplate="%{y:,.0f} kWh"))
    fig.add_vline(x=now, line=dict(color=NORMAL, width=1, dash="dot"))
    fig.add_annotation(x=now, y=1, yref="paper", text="now", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(color=MUTED, size=12), xshift=4)
    tbl = pd.DataFrame({"Hour": f.index.strftime("%a %d %b %H:%M"), "Actual kWh": act.reindex(f.index).round(1).values,
                        "Forecast kWh": f.forecast.round(1).values, "Low kWh": f.low.round(1).values, "High kWh": f.high.round(1).values})
    with box:
        chart(layout(fig, 380).update_yaxes(title="kWh per hour"), tbl)
    if t:
        st.write("")
        section(f"Forecast for {day}, by building", "Day totals. Low and high add up each hour's 80% range, so the day range is wide.")
        day0 = pd.Timestamp(t["date"])
        ff = db.forecasts(con, site, day0 - pd.Timedelta(hours=1), day0 + pd.Timedelta(hours=23))
        g = ff.groupby("building").agg(low=("low", "sum"), fc=("forecast", "sum"), high=("high", "sum")).reset_index()
        g["cost"] = g.fc * core.TARIFF_INR
        g["building"] = g.building.replace({"Campus": "Whole campus"})
        g = g.sort_values("fc", ascending=False)
        g.columns = ["Building", "Low (kWh)", "Forecast (kWh)", "High (kWh)", "Cost (₹)"]
        st.dataframe(g.style.format({"Low (kWh)": "{:,.0f}", "Forecast (kWh)": "{:,.0f}", "High (kWh)": "{:,.0f}",
                                     "Cost (₹)": "₹{:,.0f}"}), hide_index=True, width="stretch")


def assistant_page():
    page_header("AI Assistant", "Ask in plain English. It explains the numbers the system computed and never invents its own.")
    plist = A.providers()
    if plist:
        st.markdown(f'<p style="margin:0 0 10px"><span class="badge b-info"><span aria-hidden="true">●</span> AI on: '
                    f'{esc(" → ".join(p.title() for p in plist))} → offline templates</span> '
                    f'<span class="note">Answers arrive within 30 seconds or fall back to the templates.</span></p>',
                    unsafe_allow_html=True)
    else:
        st.warning("Offline mode: no AI key is set (GROQ_API_KEY or GEMINI_API_KEY), so answers come from fixed templates "
                   "using the same computed facts. See README to add a free key.", icon=":material/cloud_off:")
    key = "chat_" + site
    hist = st.session_state.setdefault(key, [])
    sug = ["Give me a summary of this week", "Why is the top alert happening?", "What will tomorrow look like?",
           "Where can we save the most energy?"]
    q = st.pills("Try a question", sug, key=f"sug_{site}_{len(hist)}")
    for h in hist:
        with st.chat_message(h["role"]):
            st.markdown(h["text"])
            if h.get("src"):
                st.caption(h["src"])
    typed = st.chat_input("Ask about energy use, alerts or the forecast")
    q = typed or q
    if q:
        F = A.facts(con, site)
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking (up to 30 seconds)…"):
                ans, src = A.ask(q, F, hist)
            st.markdown(ans)
            st.caption(src)
        hist += [dict(role="user", text=q), dict(role="assistant", text=ans, src=src)]
    if hist and st.button("Clear conversation", icon=":material/delete_sweep:"):
        st.session_state[key] = []
        st.rerun()
    with st.expander("Facts the assistant is given (for checking)", icon=":material/data_object:"):
        st.json(A.facts(con, site), expanded=False)


def quality_page():
    page_header("Data quality", "Checks that run on the meter data before any chart or model uses it.")
    raw, _ = core.load_site(site)
    au = core.audit(raw)
    au.columns = ["Building", "Hours", "Missing", "Exactly 0 kWh", "Hours stuck (5+ h same value)", "Negative"]
    q = db.quality(con, site)
    tab1, tab2, tab3 = st.tabs(["Raw meter data", "Actions taken", "The rules"])
    with tab1:
        section("Raw meter data, 2016–2017")
        st.dataframe(au, hide_index=True, width="stretch")
    with tab2:
        section("Actions taken")
        st.dataframe(q if len(q) else pd.DataFrame({"check": ["-"], "building": ["-"], "action": ["No problems needed fixing"]}),
                     hide_index=True, width="stretch")
    with tab3:
        st.markdown("""
| Check | Rule | Action |
|---|---|---|
| Missing hours | gap of up to 3 hours | filled by a straight line between neighbours |
| False zeros | more than 5% of a meter's readings are exactly 0 kWh | meter rejected |
| Stuck meter | same value 6+ hours, or 0 kWh for 3+ hours | "Meter stuck" alert |
| Glitch | all meters fall below half of normal in the same hour | replaced like a gap (a logging glitch, not real use) |
| Negative values | below 0 kWh | set to missing |
""")


def accuracy_page():
    page_header("Model accuracy", "Settings were chosen on 2016 data, then tested on data the system never saw: 2017 and a second campus.")
    v = json.load(open(os.path.join(core.DATA, "validation.json")))
    F, W = v["Fox"], v["Wolf"]
    cut = lambda s: (1 - v[s]["forecast_mean"]["cvrmse"] / v[s]["forecast_mean"]["naive_cvrmse"]) * 100
    kpi_cards([("Forecast error cut vs naive", f"{cut('Fox'):.0f}% / {cut('Wolf'):.0f}%", "Fox / Wolf, 2017", "good"),
               ("Inside the 80% range", f"{F['forecast_mean']['coverage80']:.0f}% / {W['forecast_mean']['coverage80']:.0f}%",
                "of hours (target 80%)", ""),
               ("Test faults caught", f"{F['final_rule']['fault_recall']:.0%} / {W['final_rule']['fault_recall']:.0%}",
                "140 test faults per campus", ""),
               ("Night-waste benchmark", f"{v['benchmark']['n']} buildings", f"{v['benchmark']['sites']} campuses, BDG2 2016", "")])
    tab1, tab2 = st.tabs(["Forecast", "Fault detection"])
    tab1.markdown('<p class="section">Forecast, every building (2017, retrained each month)</p>', unsafe_allow_html=True)
    rows = []
    for s_ in ["Fox", "Wolf"]:
        for b, m in v[s_]["forecast"].items():
            rows.append([s_, b, m["mape"], m["cvrmse"], "yes" if m["cvrmse"] <= 30 else "no", m["coverage80"], m["naive_cvrmse"],
                         (1 - m["cvrmse"] / m["naive_cvrmse"]) * 100])
    t = pd.DataFrame(rows, columns=["Campus", "Building", "MAPE %", "CV(RMSE) %", "Meets ASHRAE (≤30%)", "Inside 80% range %",
                                    "Naive CV(RMSE) %", "Error cut vs naive %"])
    tab1.dataframe(t.style.format({c: "{:.1f}" for c in ["MAPE %", "CV(RMSE) %", "Inside 80% range %", "Naive CV(RMSE) %",
                                                        "Error cut vs naive %"]}), hide_index=True, width="stretch",
                 height=38 + 35 * len(t))
    tab1.caption("Naive = 'same hour last week'. CV(RMSE) is the ASHRAE Guideline 14 measure. Fox-Delma switched in 2017 to a very sharp "
               "schedule and closed for two weeks in June, so its hourly error is high; its daily totals are within about 12% (median).")
    tab2.markdown('<p class="section">Fault detection (140 test faults added to each campus\'s real 2017 data)</p>',
                  unsafe_allow_html=True)
    names = [("final_rule", "Final rule (used in the app)"), ("first_review_rule", "Rule from first review"),
             ("xgb_own_campus", "XGBoost (trained on this campus)"), ("xgb_trained_on_fox", "XGBoost (trained on Fox only)")]
    rows = []
    for s_ in ["Fox", "Wolf"]:
        for k, lab in names:
            if k in v[s_]:
                x = v[s_][k]
                rows.append([s_, lab, f"{x['faults_caught']}/{x['faults_total']}", x["alert_precision"],
                             x["alerts_per_building_week"], x["f1"], x.get("auc")])
    t = pd.DataFrame(rows, columns=["Campus", "Method", "Faults caught", "Alerts that were right", "Alerts / building / week",
                                    "Hourly F1", "AUC"])
    tab2.dataframe(t.style.format({"Alerts that were right": "{:.0%}", "Alerts / building / week": "{:.2f}", "Hourly F1": "{:.2f}",
                                 "AUC": "{:.3f}"}, na_rep="–"), hide_index=True, width="stretch")
    tab2.caption("Alerts less than a day apart count as one alert, as in the app. An alert that is not on a test fault counts as wrong even "
               "if the real data had something unusual there, so 'right' is a lower bound. The rule is used because it is about as "
               "accurate as XGBoost and every alert can be explained in one sentence.")


# ------------------------------------------------------------------ navigation + replay controls
pg = st.navigation([
    st.Page(overview, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
    st.Page(buildings_page, title="Buildings", icon=":material/apartment:", url_path="buildings"),
    st.Page(alerts_page, title="Alerts", icon=":material/notifications:", url_path="alerts"),
    st.Page(forecast_page, title="Forecast", icon=":material/insights:", url_path="forecast"),
    st.Page(assistant_page, title="AI Assistant", icon=":material/auto_awesome:", url_path="assistant"),
    st.Page(quality_page, title="Data quality", icon=":material/fact_check:", url_path="data-quality"),
    st.Page(accuracy_page, title="Model accuracy", icon=":material/verified:", url_path="model-accuracy"),
], position="sidebar")

with st.sidebar:
    st.divider()
    st.markdown("**Replay clock**", help="Real 2017 readings arrive as you move the clock; the system checks them and makes alerts.")
    st.markdown(f'<p class="side-now">Now: <b>{now:%a %d %b %Y, %H:%M}</b></p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    step = None
    if c1.button("+1 h", width="stretch", help="Receive the next hour of readings"): step = 1
    if c2.button("+1 day", width="stretch", help="Receive the next 24 hours of readings"): step = 24
    if c3.button("+1 wk", width="stretch", help="Receive the next 7 days of readings"): step = 168
    if step:
        with st.spinner("Receiving readings and checking…"):
            r = db.advance(con, site, step)
        st.toast(f"{r['new_readings']:,} new readings · {r['new_alerts']} new alert(s)", icon=":material/sync:")
        st.rerun()
    with st.expander("Demo: add a test fault", icon=":material/science:"):
        bl = db.building_table(con, site).building.tolist()
        tb = st.selectbox("Building", bl, key="tf_b")
        th = st.slider("Hours", 2, 24, 8, help="How long the extra load lasts")
        if st.button("Add fault (1.5× use)", width="stretch"):
            db.add_test_fault(con, site, tb, th, 1.5)
            st.success(f"The next {th} h of {tb} will read 1.5× higher. Move the clock forward to see the alert.")
        if st.button("Reset replay to 1 Mar 2017", width="stretch", icon=":material/restart_alt:"):
            db.reset(con, site)
            st.session_state.pop("chat_" + site, None)
            st.rerun()
    st.caption(f"Real meter data from the Building Data Genome Project 2. ₹ at an assumed ₹{core.TARIFF_INR:.0f}/kWh. "
               f"Version {APP_VERSION}.")

pg.run()
