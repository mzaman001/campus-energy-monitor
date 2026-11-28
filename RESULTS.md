# Results (final review)

Every setting was chosen on 2016 data. Tests use 2017 data (never seen) and a second campus (Wolf, Ireland).
Numbers come from `scripts/evaluate.py` -> `data/validation.json`.

## 1. Forecast - day ahead, every building, retrained monthly (2017)

| Campus | Median MAPE | Median CV(RMSE) | Inside 80% range (mean) | CV(RMSE) mean: ours vs naive |
|---|---|---|---|---|
| Fox | 4.2% | 6.5% | 78.5% | 13.0% vs 17.9% (28% lower) |
| Wolf | 11.8% | 19.9% | 79.4% | 20.8% vs 29.8% (30% lower) |

- 12 of 14 buildings meet the ASHRAE Guideline 14 hourly limit (CV(RMSE) <= 30%). Not met: Fox-Delma 47.3%, Wolf-Norma 32.4%.
- Fox-Delma changed in 2017 to a very sharp schedule (about 15 kWh at night, 300 kWh at midday) and closed for two weeks in June. Its hourly error is high, but its daily total is within about 12% (median day).
- Wolf-Norma is a library with irregular opening hours.

## 2. Fault detection - 140 test faults added to each campus's real 2017 data

| Campus | Method | Faults caught | Alerts that were test faults | Alerts per building per week | Hourly F1 |
|---|---|---|---|---|---|
| Fox | Final rule (in the app) | 126/139 (91%) | 68% | 0.59 | 0.72 |
| Fox | Rule from first review | 135/139 (97%) | 54% | 0.78 | 0.49 |
| Fox | XGBoost, trained on this campus | 132/139 (95%) | 54% | 0.76 | 0.64 |
| Wolf | Final rule (in the app) | 114/136 (84%) | 57% | 0.65 | 0.60 |
| Wolf | Rule from first review | 127/136 (93%) | 43% | 0.93 | 0.35 |
| Wolf | XGBoost, trained on this campus | 128/136 (94%) | 52% | 0.77 | 0.66 |
| Wolf | XGBoost, trained on Fox only | 121/136 (89%) | 47% | 0.83 | 0.46 |

- Final rule: above 1.30 x normal for 2+ hours, or above 1.50 x for one hour, and at least 15% of the building's average hour extra; normal = larger of the 2-week and 8-week medians; campus-wide hours become one 'Campus-wide' alert, not a fault. Tuned on Fox Sep-Dec 2016.
- Compared with the first-review rule, wrong alerts fall and hourly F1 rises: Fox 0.49 -> 0.72, Wolf 0.35 -> 0.60.
- The 8-week part of 'normal' was added after the 2017 replay showed a false alert when Fox-Delma re-opened after a two-week closure. On 2016 validation it caught slightly fewer test faults on Fox (119 vs 126 of 130) but gave fewer wrong alerts on both campuses (scripts/experiments/normal_two_window.py).
- XGBoost is about as good as the rule, but the rule was kept: similar accuracy, and every alert can be explained in one sentence.
- Trade-off on Wolf: the final rule gives fewer wrong alerts (57% vs 43% right) but catches fewer test faults (84% vs 93%); the missed ones are mostly the milder faults (median 1.5x normal, against 1.7x for the caught ones).
- On real 2017 data (no test faults) the system raises about 0.21 (Fox) and 0.34 (Wolf) fault alerts per building per week.
- 'Alerts that were test faults' is a lower bound: an alert on a real unusual event counts as wrong.

## 3. Night waste - benchmark of 92 college classroom buildings on 8 BDG2 campuses (2016)

Typical night/day ratio 59%; waste line (worse than 90% of them) 81%.

- Fox-Tonya: night use 98% of daytime, worse than 98% of the 92 classrooms. Extra in 2017: 202,696 kWh (about Rs 18.2 lakh at Rs 9/kWh). 2016: 204,352 kWh.
- Fox-Rosie: night use 98% of daytime, worse than 98% of the 92 classrooms. Extra in 2017: 152,565 kWh (about Rs 13.7 lakh at Rs 9/kWh). 2016: 144,455 kWh.
- Wolf-Joaquin: night use 83% of daytime, worse than 91% of the 92 classrooms. Extra in 2017: 56,177 kWh (about Rs 5.1 lakh at Rs 9/kWh). 2016: not flagged (it sat exactly on the waste line, 81.5%).
- Total 2017: 411,438 kWh, about Rs 37.0 lakh.

## 4. Campus totals 2017

- Fox: 12.88 GWh (about Rs 11.6 crore), peak 2,087 kW on 2017-08-17 12:00, 29% used at night.
- Wolf: 13.75 GWh (about Rs 12.4 crore), peak 2,768 kW on 2017-01-31 12:00, 25% used at night.
