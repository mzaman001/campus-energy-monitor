"""
AI assistant: answers questions about the campus in plain English.

How it stays correct: the assistant is never asked to look at raw data or do maths.
The app first computes the facts (KPIs, alerts, forecasts, waste) and passes them as JSON.
The language model only explains those facts. If a fact is not in the JSON it must say so.

Two modes
  Gemini   - when GEMINI_API_KEY is set (free key from Google AI Studio). Model from GEMINI_MODEL.
  Offline  - no key or no internet: answers are built from fixed templates using the same facts.
"""
from __future__ import annotations
import json
import os
import re
import numpy as np
import pandas as pd
from . import core, db

DEFAULT_MODEL = "gemini-2.5-flash"   # stable model; if a key cannot use it, the app finds one it can (see _gemini)

SYSTEM = """You are the energy assistant inside "Campus Energy Monitor", used by a university facilities team.
Rules:
1. Use ONLY the numbers and names in the FACTS JSON. Never invent or estimate a number that is not there.
2. If the answer is not in FACTS, say "I don't have that in the current data" and suggest which page of the app to check.
3. Plain, simple English. Short sentences. At most 120 words unless the user asks for detail.
4. When you mention energy, give kWh and the rupee cost with the ₹ sign (FACTS gives the tariff: 1 kWh = ₹9, an assumed rate). Use lakh/crore for big amounts.
5. For an alert, explain: what was seen, how it compares with normal, the likely everyday cause (for example lights,
   HVAC or a machine left on, a changed schedule, an event, or a meter problem), and one concrete check to do.
   Say "likely" - you cannot be sure of the cause.
6. For a forecast, give the expected total and the 80% range, and the busiest hour.
7. Do not give safety-critical electrical instructions; say a qualified electrician should check equipment."""


# ------------------------------------------------------------------ facts
def _r(x, n=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def facts(con, site: str) -> dict:
    now = db.get_clock(con, site)
    w = db.wide(con, site, now - pd.Timedelta(days=14), now)
    last, prev = w.loc[now - pd.Timedelta(days=7):], w.loc[:now - pd.Timedelta(days=7)]
    k_last, k_prev = core.kpis(last), core.kpis(prev)
    bt = db.building_table(con, site)
    uses = dict(bt[["building", "use"]].values)
    nr = core.night_ratios(db.wide(con, site, now - pd.Timedelta(days=28), now), uses)
    al = alerts_view(con, site)
    act = al[(al.status == "open") & (al.priority != "Low") & (al.end_ts >= now - pd.Timedelta(days=14))].copy()
    act["p"] = act.priority.map({"High": 0, "Medium": 1})
    open_al = act.sort_values(["p", "excess_kwh"], ascending=[True, False]).head(12)
    tom = forecast_tomorrow(con, site)
    F = dict(
        site=site, now=str(now), tariff_inr_per_kwh=core.TARIFF_INR,
        last_7_days=dict(total_kwh=_r(k_last["total_kwh"], 0), cost_inr=_r(k_last["cost_inr"], 0),
                         peak_kw=_r(k_last["peak_kw"]), peak_time=str(k_last["peak_time"]),
                         night_share_pct=_r(k_last["offhours_share"] * 100)),
        change_vs_previous_week_pct=_r((k_last["total_kwh"] / k_prev["total_kwh"] - 1) * 100) if k_prev["total_kwh"] else None,
        buildings=[dict(name=r.building, use=r.use) for r in bt.itertuples()],
        night_use_last_28_days=[dict(building=r.building, use=r.use, night_vs_day_pct=_r(r.ratio * 100, 0),
                                     typical_classroom_pct=_r(r.peer_ratio * 100, 0), waste_line_pct=_r(r.waste_line * 100, 0),
                                     worse_than_pct_of_92_classrooms=_r(r.worse_than_pct, 0) if r.use == "College Classroom" else None,
                                     flagged_as_waste=bool(r.waste_flag),
                                     extra_kwh_28_days=_r(r.excess_kwh, 0), extra_inr_28_days=_r(r.excess_inr, 0))
                                for r in nr.itertuples()],
        open_alerts=[alert_fact(a) for a in open_al.itertuples()],
        open_alert_count_last_14_days=int(len(act)),
        low_priority_alerts_not_listed=int(((al.status == "open") & (al.priority == "Low")).sum()),
        open_alerts_older_than_14_days=int(((al.status == "open") & (al.end_ts < now - pd.Timedelta(days=14))).sum()),
        tomorrow_forecast=tom,
        how_the_system_works=dict(
            normal_value="median of the same building, same hour and same day type (weekday or weekend) over the last 2 weeks, or the last 8 weeks if that is higher",
            high_use_rule=(f"fault alert when use is above {core.RULE_K} x normal for 2 or more hours in a row, or above "
                           f"{core.SPIKE_K} x normal for one hour, with at least {core.MIN_EXCESS:.0%} of the building's average hour extra "
                           "(numbers tuned on 2016 data). If half or more of the buildings "
                           "are high at the same time it is a 'Campus-wide' alert: likely an event or schedule, not a fault"),
            night_waste_rule=("night (22-06) power divided by weekday daytime (09-17) power, compared with 92 college classroom "
                              "buildings from 8 campuses in the BDG2 dataset; flagged if worse than 90% of them; saving = "
                              "night use above a typical (median) classroom"),
            forecast_model="XGBoost quantile model retrained every month; inputs: temperature, hour, weekday, holiday, the same hour yesterday, 2 days ago and last week",
            range="80% range: the real value should fall inside it about 8 times out of 10"),
    )
    return F


def alert_fact(a) -> dict:
    return dict(id=int(a.id), building=a.building, kind=a.kind, priority=a.priority,
                start=str(a.start_ts), end=str(a.end_ts), hours=int(a.hours),
                times_normal=_r(a.peak_ratio, 2), extra_kwh=_r(a.excess_kwh, 0), extra_inr=_r(a.inr, 0),
                campus_wide=bool(getattr(a, "campus_wide", False)), status=a.status,
                start_hour=pd.Timestamp(a.start_ts).hour, weekday=pd.Timestamp(a.start_ts).day_name(),
                test_fault=bool(a.test_fault))


def alerts_view(con, site: str) -> pd.DataFrame:
    a = db.alerts(con, site)
    a["campus_wide"] = a.kind == "Campus-wide"
    return a


def forecast_tomorrow(con, site: str) -> dict:
    now = db.get_clock(con, site)
    day0 = now.normalize() + pd.Timedelta(days=1) if now.hour else now.normalize()
    f = db.forecasts(con, site, day0 - pd.Timedelta(hours=1), day0 + pd.Timedelta(hours=23))
    if f.empty:
        return {}
    c = f[f.building == "Campus"].set_index("ts")
    per = f[f.building != "Campus"].groupby("building").forecast.sum().sort_values(ascending=False)
    return dict(date=str(day0.date()), weekday=day0.day_name(), campus_total_kwh=_r(c.forecast.sum(), 0),
                campus_range_kwh=[_r(c.low.sum(), 0), _r(c.high.sum(), 0)],
                campus_cost_inr=_r(c.forecast.sum() * core.TARIFF_INR, 0),
                busiest_hour=f"{c.forecast.idxmax().hour:02d}:00", busiest_hour_kw=_r(c.forecast.max()),
                by_building_kwh={b: _r(v, 0) for b, v in per.items()})


# ------------------------------------------------------------------ answering
def _secret(name: str, default: str | None = None) -> str | None:
    """Environment variable first (local run), then Streamlit secrets (Streamlit Community Cloud)."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        import streamlit as st
        return str(st.secrets[name]) if name in st.secrets else default
    except Exception:
        return default


def providers() -> list[str]:
    """AI services with a key set, in the order they are tried. Groq first: free and very fast."""
    out = []
    if _secret("GROQ_API_KEY"):
        out.append("groq")
    if _secret("GEMINI_API_KEY"):
        try:
            import google.genai  # noqa: F401
            out.append("gemini")
        except Exception:
            pass
    return out


def mode() -> str:
    p = providers()
    return p[0] if p else "offline"


def model_name() -> str:
    if mode() == "groq":
        return _LAST.get("groq_model") or GROQ_MODELS[0]
    return _MODEL_CACHE.get(_secret("GEMINI_API_KEY")) or _secret("GEMINI_MODEL", DEFAULT_MODEL)


def provider_label() -> str:
    return {"groq": f"Groq ({model_name()})", "gemini": f"Gemini ({model_name()})"}.get(mode(), "offline templates")


TIME_LIMIT_S = 30   # the whole AI answer must arrive within this; otherwise the offline answer is shown
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]   # free on Groq (console.groq.com)
_LAST: dict = {}


def _groq(question: str, F: dict, history: list[dict]) -> str:
    """Groq's OpenAI-compatible chat endpoint, called with the Python standard library (no extra package)."""
    import urllib.request, urllib.error
    msgs = [{"role": "system", "content": SYSTEM}]
    for h in history[-6:]:
        msgs.append({"role": "user" if h["role"] == "user" else "assistant", "content": h["text"]})
    msgs.append({"role": "user", "content": "FACTS:\n" + json.dumps(F, default=str) + "\n\nQUESTION: " + question})
    errors = []
    for model in [_secret("GROQ_MODEL")] + GROQ_MODELS:
        if not model:
            continue
        body = json.dumps({"model": model, "messages": msgs, "temperature": 0.2, "max_tokens": 1500}).encode()
        req = urllib.request.Request("https://api.groq.com/openai/v1/chat/completions", data=body, method="POST",
                                     headers={"Authorization": "Bearer " + _secret("GROQ_API_KEY"),
                                              "Content-Type": "application/json", "User-Agent": "campus-energy-monitor"})
        try:
            with urllib.request.urlopen(req, timeout=12) as r:
                d = json.loads(r.read().decode())
            txt = (d["choices"][0]["message"].get("content") or "").strip()
            if txt:
                _LAST["groq_model"] = model
                return txt
            errors.append(f"{model}: empty answer")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="ignore")[:150]
            errors.append(f"{model}: HTTP {e.code} {detail}")
            if e.code in (401, 403):
                break
        except Exception as e:
            errors.append(f"{model}: {str(e)[:120]}")
    raise RuntimeError(" | ".join(errors[-2:]))


def ask(question: str, F: dict, history: list[dict] | None = None) -> tuple[str, str]:
    """Returns (answer, source label). Tries Groq, then Gemini (whichever keys are set), then the offline
    templates. The whole thing never waits more than TIME_LIMIT_S."""
    import concurrent.futures as cf, time
    plist = providers()
    if not plist:
        return offline_answer(question, F), "Offline answer (no AI key set)"
    deadline = time.time() + TIME_LIMIT_S
    reasons = []
    for p in plist:
        left = deadline - time.time()
        if left <= 1:
            break
        ex = cf.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_groq if p == "groq" else _gemini, question, F, history or [])
        try:
            ans = fut.result(timeout=left)
            label = f"Groq ({_LAST.get('groq_model')})" if p == "groq" else f"Gemini ({_MODEL_CACHE.get(_secret('GEMINI_API_KEY'))})"
            return ans, label
        except cf.TimeoutError:
            reasons.append(f"{p}: no answer in time")
        except Exception as e:
            reasons.append(f"{p}: {str(e).splitlines()[0][:200]}")
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    return offline_answer(question, F), "Offline answer - AI not reachable (" + " | ".join(reasons) + ")"


_MODEL_CACHE: dict = {}
PREFERRED = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]   # stable models with free-tier access; lite is less busy


def candidates(names_actions: list[tuple[str, list]]) -> list[str]:
    """Flash text models from the account's model list: stable before preview, newest version first.
    Skips lite, image, audio, TTS, live and embedding variants."""
    import re as _re
    bad = ("lite", "image", "audio", "tts", "live", "embed", "thinking", "learnlm", "gemma", "robotics", "computer", "exp")
    ok = [n.split("/")[-1] for n, acts in names_actions
          if "flash" in n and not any(b in n for b in bad) and (not acts or "generateContent" in acts)]
    def key(n):
        v = _re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return ("preview" not in n, float(v.group(1)) if v else 0.0, not _re.search(r"-\d{3}$", n))
    return sorted(dict.fromkeys(ok), key=key, reverse=True)


def pick_model(names_actions):
    c = candidates(names_actions)
    return c[0] if c else None


def _gemini(question: str, F: dict, history: list[dict]) -> str:
    from google import genai
    from google.genai import types
    key = _secret("GEMINI_API_KEY")
    # 12 s limit per request and no automatic retries, so the page never hangs on "Thinking..."
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=12000, retry_options=types.HttpRetryOptions(attempts=1)))
    contents = []
    for h in history[-6:]:
        contents.append(types.Content(role="user" if h["role"] == "user" else "model", parts=[types.Part(text=h["text"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text="FACTS:\n" + json.dumps(F, default=str) + "\n\nQUESTION: " + question)]))
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2, max_output_tokens=2048)
    if key in _MODEL_CACHE:
        order = [_MODEL_CACHE[key]]
    else:
        order = [m for m in dict.fromkeys([_secret("GEMINI_MODEL")] + PREFERRED) if m]
    errors = []
    for attempt in range(2):
        for model in order:
            try:
                r = client.models.generate_content(model=model, contents=contents, config=cfg)
                _MODEL_CACHE[key] = model
                return (r.text or "").strip() or "The AI returned an empty answer. Please ask again."
            except Exception as e:
                msg = str(e)
                errors.append(f"{model}: {msg.splitlines()[0][:120]}")
                if any(c in msg for c in ("API_KEY_INVALID", "PERMISSION_DENIED", "401")):
                    raise
        if attempt == 0:   # none of the usual names worked: ask Google which Flash models this key has
            _MODEL_CACHE.pop(key, None)
            try:
                listed = candidates([(m.name or "", list(m.supported_actions or [])) for m in client.models.list()])
            except Exception as e:
                errors.append(f"list models: {str(e)[:120]}")
                break
            order = [m for m in listed if m not in order][:3]
            if not order:
                break
    raise RuntimeError(" | ".join(errors[-3:]))


def explain_alert_question(a: dict) -> str:
    return f"Explain alert #{a['id']} ({a['kind']} in {a['building']}) in simple words and tell me what to check."


# ------------------------------------------------------------------ offline templates
def inr(x: float) -> str:
    """Indian style: Rs 4.2 lakh, Rs 1.3 crore."""
    if x >= 1e7:
        return f"₹{x / 1e7:.2f} crore"
    if x >= 1e5:
        return f"₹{x / 1e5:.1f} lakh"
    return f"₹{x:,.0f}"


def _money(kwh):
    return f"{kwh:,.0f} kWh (about {inr(kwh * core.TARIFF_INR)})"


def offline_answer(q: str, F: dict) -> str:
    ql = q.lower()
    m = re.search(r"#\s*(\d+)", ql)
    if m or "alert" in ql or "why" in ql or "explain" in ql:
        al = ([F["selected_alert"]] if F.get("selected_alert") else []) + F["open_alerts"]
        a = next((x for x in al if m and x["id"] == int(m.group(1))), None if m else (al[0] if al else None))
        if a is None and m:
            return f"Alert #{m.group(1)} is not among the open alerts I was given."
        if a is None:
            return "There are no open alerts right now."
        return explain_alert_offline(a)
    if any(w in ql for w in ["tomorrow", "forecast", "predict", "next day", "expect", "next 24"]):
        t = F.get("tomorrow_forecast") or {}
        if not t:
            return "I don't have a forecast for tomorrow in the current data."
        top = ", ".join(f"{b} {v:,.0f} kWh" for b, v in list(t["by_building_kwh"].items())[:3])
        return (f"Next day ({t['weekday']} {t['date']}): the campus is expected to use about {_money(t['campus_total_kwh'])}. "
                f"80% range: {t['campus_range_kwh'][0]:,.0f} to {t['campus_range_kwh'][1]:,.0f} kWh. "
                f"Busiest hour: {t['busiest_hour']} (about {t['busiest_hour_kw']:,.0f} kW). Biggest users: {top}.")
    if any(w in ql for w in ["waste", "save", "saving", "night", "where", "action", "do first", "priority"]):
        w = [x for x in F["night_use_last_28_days"] if x["flagged_as_waste"]]
        if not w:
            return "No classroom building has unusually high night use in the last 28 days."
        lines = [f"{x['building']}: at night it uses {x['night_vs_day_pct']:.0f}% of its daytime power - worse than "
                 f"{x['worse_than_pct_of_92_classrooms']:.0f}% of 92 similar classroom buildings (typical: {x['typical_classroom_pct']:.0f}%). "
                 f"Extra in 28 days: {_money(x['extra_kwh_28_days'])}."
                 for x in sorted(w, key=lambda x: -x["extra_kwh_28_days"])]
        return "Biggest saving first:\n- " + "\n- ".join(lines) + "\nCheck the HVAC and lighting schedules of these buildings first."
    s = F["last_7_days"]
    ch = F["change_vs_previous_week_pct"]
    return (f"Last 7 days: {_money(s['total_kwh'])}. That is {abs(ch):.1f}% {'more' if ch >= 0 else 'less'} than the week before. "
            f"Peak {s['peak_kw']:,.0f} kW at {s['peak_time'][:16]}. Night share {s['night_share_pct']}%. "
            f"Open alerts needing action (last 14 days): {F['open_alert_count_last_14_days']}. Ask me about an alert, tomorrow's forecast, or where to save.")


def explain_alert_offline(a: dict) -> str:
    if a["kind"] == "Meter stuck":
        return (f"Alert #{a['id']} - {a['building']}: the meter sent the same value (or 0) for {a['hours']} hours from {a['start'][:16]}. "
                "Energy use does not stay perfectly flat, so this is likely a meter or data-link problem, not real use. "
                "Check: ask the metering team to test the meter and its connection.")
    if a["kind"] == "Level change":
        d = (a["times_normal"] - 1) * 100
        return (f"Alert #{a['id']} - {a['building']}: over the last 14 days the building used {abs(d):.0f}% "
                f"{'more' if d > 0 else 'less'} than in the 8 weeks before. A change this big usually means a schedule change, "
                "part of the building closed or opened, new equipment, or a meter replaced. Check: ask the building manager what changed.")
    if a["kind"] == "Campus-wide":
        return (f"Alert #{a['id']} - whole campus, {a['weekday']} {a['start'][:16]}: half or more of the buildings were above normal "
                f"at the same time for {a['hours']} hour(s) (campus up to {a['times_normal']}x normal, extra {a['extra_kwh']:,.0f} kWh, about {inr(a['extra_inr'])}). "
                "When many buildings rise together it is likely an event, exams, extra opening hours or very hot/cold weather, "
                "not a fault in one building. Check: the events calendar and the weather for that day.")
    night = a["start_hour"] >= 22 or a["start_hour"] < 6
    if night:
        cause = "It happened at night, so something was likely left on (HVAC, lights or a machine)."
        check = f"Check the night schedule of the HVAC and lights in {a['building']}."
    elif a["hours"] >= 6:
        cause = "It lasted many hours, so a load was likely stuck on (for example HVAC running harder or a machine not switched off)."
        check = f"Walk through {a['building']} and check large equipment."
    else:
        cause = "It was short, so it is likely a one-off: a machine starting, an event or a test."
        check = "If it repeats at the same hour, check the building schedule."
    test = " (This was a test fault added in the demo.)" if a["test_fault"] else ""
    return (f"Alert #{a['id']} - {a['building']}, {a['weekday']} {a['start'][:16]}: use was up to {a['times_normal']}x normal "
            f"for {a['hours']} hour(s). Extra energy: {a['extra_kwh']:,.0f} kWh (about {inr(a['extra_inr'])}). {cause} {check}{test}")
