# Campus Energy Monitor

A working system that watches the electricity use of campus buildings, finds waste and faults,
forecasts the next day, and explains everything in plain English with an AI assistant.

Data: **Building Data Genome Project 2** (Miller et al., *Scientific Data* 7, 368, 2020) - real hourly
meter readings. Two campuses are used: **Fox** (USA, 7 buildings) and **Wolf** (Ireland, 7 buildings), 2016-2017.

## Run it (Windows)
1. Install Python 3.13 from python.org (tick "Add python.exe to PATH").
2. Unzip this folder, open it, double-click **run_windows.bat**.
   The first run installs the packages (a few minutes). The browser opens at http://localhost:8501.

Manual way (any OS):
```
python -m venv .venv
.venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Run it online (no laptop needed)
The app is set up for Streamlit Community Cloud (free):
1. share.streamlit.io -> sign in with GitHub -> **Create app** -> this repository, branch `main`, main file `app.py`.
2. **Advanced settings**: Python 3.12 (or 3.13). In **Secrets** paste one or both keys:
   ```
   GROQ_API_KEY = "gsk_..."        # free at https://console.groq.com/keys  (tried first: fast)
   GEMINI_API_KEY = "your_key"     # free at https://aistudio.google.com/apikey  (backup)
   ```
   The assistant tries Groq, then Gemini, then the offline templates, and never waits more than 30 s.
3. Deploy. The first start takes a few minutes. The key stays in Streamlit's secrets, never in the code.

## Turn on the AI assistant (optional, free)
Without a key the assistant still works in **offline mode** (fixed templates, same facts).
To use Gemini:
1. Get a free API key at https://aistudio.google.com/apikey
2. Before `streamlit run app.py`, in the same terminal (or put `GEMINI_API_KEY = "..."` in `.streamlit/secrets.toml`, which is never uploaded):
   - Windows: `set GEMINI_API_KEY=your_key_here`
   - Mac/Linux: `export GEMINI_API_KEY=your_key_here`
3. Optional: choose the model with `set GEMINI_MODEL=gemini-flash-latest` (the default; Google keeps this name pointing at its current Flash model).

Never put the key inside the code or share it.

## How to demo it
1. **Overview** - this week's energy, cost, peak, the campus chart with the next-day forecast, and "What to do first".
2. Sidebar > **Replay clock**: press **+1 day** or **+1 wk**. New readings arrive, the checks run, alerts appear.
3. Sidebar > **Demo: add a test fault** > pick a building > *Add fault* > press **+1 day**.
   A new "High use" alert for that building appears on the **Alerts** page (marked *Test fault (demo)*).
4. On **Alerts**, tick the box at the left of a row, press **Explain this alert**, type what was found, then
   *Acknowledge* or *Resolve*.
5. **Forecast** - next day per building with an 80% range.
6. **AI Assistant** - tap "Where can we save the most energy?".
7. **Model accuracy** - test results on unseen 2017 data and the second campus.
8. *Reset replay to 1 Mar 2017* (inside the demo box) puts the clock back.

## Accessibility
- Every chart has a "Show the numbers as a table" option; charts use a colour-blind-safe blue/orange pair, and
  series also differ by line style (solid / dashed / dotted).
- Priority is shown with an icon and a word (▲ High, ● Medium, ▽ Low), never colour alone.
- Text colours meet WCAG AA contrast (4.5:1); keyboard focus is always visible; pages have proper headings and
  work on phones (the sidebar folds away).

## What is inside
```
app.py                  Streamlit app (7 pages, sidebar navigation)
assets/logo.svg         app logo
cem/core.py             cleaning, KPIs, night waste, fault rule, XGBoost forecaster and classifier
cem/db.py               SQLite database: readings, alerts (open/acknowledged/resolved), forecasts, clock
cem/assistant.py        AI assistant: builds the facts, calls Gemini, offline fallback
scripts/prepare_data.py takes the 14 buildings out of the BDG2 files -> data/fox.csv, wolf.csv
scripts/build_db.py     cleans data, computes normal values, trains monthly forecasts -> data/cem.db
scripts/evaluate.py     tests on 2017 and on the second campus -> data/validation.json
scripts/make_results.py writes RESULTS.md from data/validation.json
scripts/experiments/    how each setting was chosen on 2016 data (fault rule, forecast mode, classroom benchmark)
data/                   the data files, the database and the test results
```
To rebuild everything from the original BDG2 files (electricity.csv, metadata.csv, weather.csv from
https://github.com/buds-lab/building-data-genome-project-2):
```
python scripts/prepare_data.py path\to\bdg2_folder
python scripts/experiments/classroom_benchmark.py path\to\bdg2_folder
python scripts/build_db.py      (about 6 minutes)
python scripts/evaluate.py      (about 10 minutes)
python scripts/make_results.py
```

## Method in short
- **Cleaning**: fill gaps up to 3 h; reject a meter if more than 5% of readings are exactly 0; replace hours where
  every meter drops below half at once (logging glitch).
- **Normal value**: median of the same building, same hour, same day type (weekday/weekend) over the last 14 days,
  or over the last 56 days if that is higher (so a building re-opening after a closure is not reported as a fault;
  added after this happened in the 2017 replay - see scripts/experiments/normal_two_window.py).
- **High-use alert**: above 1.30 x normal for 2+ hours in a row, or above 1.50 x normal for one hour, and the extra
  must be at least 15% of the building's average hour (ignores tiny night blips). If half or more of
  the buildings are high in the same hour it becomes one **Campus-wide** alert (event/schedule), not a fault.
  Alerts less than a day apart are merged. Priority = extra kWh compared with a normal day of that building.
  All numbers were tuned on Fox 2016 (scripts/experiments/fault_methods.py, fault_min_excess.py) and not changed after.
- **Meter stuck** (same value 6+ h or 0 for 3+ h) and **Level change** (last 14 days vs 8 weeks before, > 30%).
- **Night waste**: night (22-06) power / weekday day (09-17) power, compared with 92 college classroom buildings on
  8 BDG2 campuses. Flag = worse than 90% of them; saving = night use above the typical (median) classroom.
- **Forecast**: XGBoost quantile regression (10th, 50th, 90th percentile). The model predicts use divided by the
  building's last-7-day average, so it follows buildings that change. Inputs: temperature, hour, weekday, month, holiday,
  same hour 1, 2 and 7 days before, and yesterday's average. Retrained every month. The 80% band is calibrated on the
  last 2 months before training ends (split-conformal).
- **Tariff**: Rs 9/kWh is an assumed rate for showing money; change `TARIFF_INR` in cem/core.py.

## Python version
Python 3.12, 3.13 or 3.14 (3.13 recommended). The package versions in requirements.txt are the exact ones the project
was tested with; they have Windows wheels for 3.12-3.14 (not yet for 3.15).
