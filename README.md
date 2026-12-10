<p align="center">
  <img src="assets/icon.svg" alt="Campus Energy Monitor logo" width="88">
</p>

<h1 align="center">Campus Energy Monitor</h1>

<p align="center">
  <b>Electricity dashboard for college campuses: finds waste and faults, forecasts the next day,<br>
  and explains every alert in plain English.</b>
</p>

<p align="center">
  <a href="https://campus-energy-monitor-rphtjye6gdhvkaud4qkjro.streamlit.app/"><img alt="Live demo" src="https://img.shields.io/badge/Live%20demo-open%20the%20app-156082?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-quantile%20forecast-2E7D32">
  <img alt="Data" src="https://img.shields.io/badge/Data-BDG2%20(CC%20BY%204.0)-667085">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue"></a>
</p>

<p align="center">
  <img src="screenshots/1_overview.png" alt="Overview page: weekly energy, cost and peak cards, campus chart with next-day forecast, and a ranked What to do first list" width="900">
</p>

---

## Problem statement

College buildings use a large share of their electricity when nobody is inside: HVAC, lights and lab equipment
are left running at night and on weekends. Facilities teams usually see only a monthly bill, so a fault can run
for weeks before anyone notices, and the meter data that could show it sits unused because it is hard to read.

## What it does

| What | How |
|---|---|
| **Watches** | Real hourly meter readings from 14 buildings on two campuses arrive through a replay clock, as if live. |
| **Finds faults** | A simple, explainable rule flags unusual use against each building's own normal, plus stuck meters and level changes. |
| **Finds waste** | Night use is compared with 92 real classroom buildings to show which ones waste energy, in kWh and ₹. |
| **Forecasts** | XGBoost predicts every building's next day with an honest 80% range. |
| **Explains** | An AI assistant turns the computed facts into plain-English answers; it never calculates anything itself. |

## Key results

Every setting was chosen on 2016 data. All tests use **2017 data the system never saw** and a **second campus**
(Wolf, Ireland). Full numbers: [RESULTS.md](RESULTS.md).

| Result | Fox (USA) | Wolf (Ireland) |
|---|---|---|
| Forecast error, median MAPE | **4.2%** | 11.8% |
| Actual values inside the 80% range | 78.5% | 79.4% |
| Forecast error vs a naive "same as last week" | **28% lower** | **30% lower** |
| Test faults caught (out of ~140 added) | **126 / 139 (91%)** | 114 / 136 (84%) |
| Fault alerts per building per week on real data | 0.21 | 0.34 |

- 12 of 14 buildings meet the ASHRAE Guideline 14 hourly accuracy limit (CV(RMSE) ≤ 30%).
- 3 buildings waste energy at night: **411,438 kWh in 2017, about ₹37 lakh** at an assumed ₹9/kWh.

## Screenshots

| Alerts | Forecast |
|---|---|
| <img src="screenshots/3_alerts.png" alt="Alerts page with priority badges and a chart of actual versus normal use" width="440"> | <img src="screenshots/4_forecast.png" alt="Forecast page with the next-day forecast and its 80% range" width="440"> |
| **Buildings** | **AI Assistant** |
| <img src="screenshots/2_buildings.png" alt="Buildings page comparing actual and normal use and night use" width="440"> | <img src="screenshots/5_ai_assistant.png" alt="AI Assistant page with suggested questions and an answer" width="440"> |

## Pages

| Page | What you see |
|---|---|
| Overview | This week's energy, cost and peak, the campus chart with tomorrow's forecast, and a ranked "What to do first" list |
| Buildings | One building's actual vs normal use, and night use of every building against the classroom benchmark |
| Alerts | Filter, open, explain, acknowledge or resolve alerts, with a note of what was found |
| Forecast | Next day for every building with an 80% range, and last week's accuracy |
| AI Assistant | Ask questions in plain English; suggested questions to start |
| Data quality | Gaps filled, meters rejected and logging glitches removed |
| Model accuracy | Test results on unseen 2017 data and the second campus |

## How it works

```mermaid
flowchart LR
    A[BDG2 meter files<br>+ weather] --> B[Clean<br>gaps, zeros, glitches]
    B --> C[(SQLite<br>readings, alerts,<br>forecasts, clock)]
    C --> D[Fault rule<br>+ night waste]
    C --> E[XGBoost forecast<br>10th / 50th / 90th]
    D --> F[Facts]
    E --> F
    F --> G[Dashboard<br>7 pages]
    F --> H[AI assistant<br>Groq → Gemini → offline]
    H --> G
```

<details>
<summary><b>Method in detail</b></summary>

- **Cleaning**: fill gaps up to 3 h; reject a meter if more than 5% of readings are exactly 0; replace hours where
  every meter drops below half at once (logging glitch).
- **Normal value**: median of the same building, same hour, same day type (weekday/weekend) over the last 14 days,
  or over the last 56 days if that is higher (so a building re-opening after a closure is not reported as a fault).
- **High-use alert**: above 1.30 × normal for 2+ hours in a row, or above 1.50 × normal for one hour, and the extra
  must be at least 15% of the building's average hour. If half or more of the buildings are high in the same hour it
  becomes one **Campus-wide** alert (event or schedule), not a fault. Alerts less than a day apart are merged.
  Priority = extra kWh compared with a normal day of that building. Tuned on Fox 2016, not changed after.
- **Meter stuck** (same value 6+ h, or 0 for 3+ h) and **Level change** (last 14 days vs the 8 weeks before, > 30%).
- **Night waste**: night (22–06) power ÷ weekday day (09–17) power, compared with 92 college classroom buildings on
  8 BDG2 campuses. Flag = worse than 90% of them; saving = night use above the typical (median) classroom.
- **Forecast**: XGBoost quantile regression (10th, 50th, 90th percentile) on use ÷ the building's last-7-day average.
  Inputs: temperature, hour, weekday, month, holiday, same hour 1, 2 and 7 days before, and yesterday's average.
  Retrained every month; the 80% band is calibrated on the last 2 months (split-conformal).
- **AI assistant**: the app computes the facts (alerts, kWh, ₹, forecast) and sends only those as JSON. Groq
  (`openai/gpt-oss-120b`) answers first, Google Gemini is the backup, and fixed offline templates answer if both
  fail. An answer never takes more than 30 seconds.
- **Tariff**: ₹9/kWh is an assumed rate for showing money; change `TARIFF_INR` in `cem/core.py`.

</details>

## Run locally

**Windows, easiest:** install Python 3.13 from python.org (tick "Add python.exe to PATH"), then double-click
`run_windows.bat`. The first run installs the packages (a few minutes) and opens http://localhost:8501.

**Any OS:**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**AI assistant (optional, free).** Without a key it still answers in offline mode with the same facts. To use the AI,
set one or both keys as environment variables, or put them in `.streamlit/secrets.toml` (never committed):
```toml
GROQ_API_KEY = "gsk_..."      # free at https://console.groq.com/keys (tried first)
GEMINI_API_KEY = "..."        # free at https://aistudio.google.com/apikey (backup)
```
Never put a key in the code.

### Try the demo

1. Sidebar → **Replay clock** → press **+1 wk** twice. New readings arrive and the checks run.
2. Sidebar → **Demo: add a test fault** → pick a building → **Add fault (1.5× use)** → press **+1 day**.
3. **Alerts** → tick the row → **Explain this alert** → write what was found → **Acknowledge** or **Resolve**.
4. **AI Assistant** → tap "Where can we save the most energy?".
5. **Reset replay to 1 Mar 2017** (inside the demo box) to start again.

## Accessibility

- Every chart has a "Show the numbers as a table" option.
- Colours are colour-blind safe (blue/orange), and lines also differ by style (solid, dashed, dotted).
- Priority is shown with a symbol and a word (▲ High, ● Medium, ▽ Low), never colour alone.
- Text meets WCAG AA contrast, keyboard focus is always visible, and the layout works on phones.

## Project structure

```
app.py                    the dashboard (7 pages)
assets/                  logo and icon
cem/core.py               cleaning, KPIs, night waste, fault rule, XGBoost forecaster
cem/db.py                 SQLite: readings, alerts, forecasts, replay clock
cem/assistant.py          facts for the AI, Groq → Gemini → offline answers
scripts/prepare_data.py   takes the 14 buildings out of the BDG2 files
scripts/build_db.py       cleans data, computes normal values, trains forecasts → data/cem.db
scripts/evaluate.py       tests on 2017 and the second campus → data/validation.json
scripts/make_results.py   writes RESULTS.md
scripts/experiments/      how each setting was chosen on 2016 data
data/                     prepared data, database and test results
screenshots/              the pages above
```

<details>
<summary><b>Rebuild everything from the original BDG2 files</b></summary>

Download `electricity.csv`, `metadata.csv` and `weather.csv` from
[buds-lab/building-data-genome-project-2](https://github.com/buds-lab/building-data-genome-project-2), then:
```bash
python scripts/prepare_data.py path/to/bdg2_folder
python scripts/experiments/classroom_benchmark.py path/to/bdg2_folder
python scripts/build_db.py        # about 6 minutes
python scripts/evaluate.py        # about 10 minutes
python scripts/make_results.py
```
</details>

## Data

| Dataset | Used for | Licence |
|---|---|---|
| [Building Data Genome Project 2](https://github.com/buds-lab/building-data-genome-project-2) (Miller et al., *Scientific Data* 7, 368, 2020) | Hourly electricity and weather, Fox and Wolf campuses, 2016–2017 (245,616 readings) | CC BY 4.0 |
| Same dataset, 92 college classroom buildings on 8 campuses | Night-waste benchmark | CC BY 4.0 |

## Limitations

- Readings are replayed from 2016–2017, not streamed from live meters.
- Two buildings miss the ASHRAE accuracy limit: Fox-Delma (very sharp new schedule) and Wolf-Norma (library with
  irregular hours).
- The forecast uses the real temperature of the day, not a weather forecast.
- "Alerts that were test faults" is a lower bound, because an alert on a real unusual event counts as wrong.
- Money uses an assumed tariff of ₹9/kWh.

## Academic context

Individual project for **Introduction to Data Visualization (23CT4706)**, B.Tech Computer Science and Technology,
Dayananda Sagar University, 2026–27, by **Muhammed Zaman**, guided by Mr Sayed Faizan Qaser.

## License

Code: [MIT](LICENSE). Data: BDG2, CC BY 4.0.
