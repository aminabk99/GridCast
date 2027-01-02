# Gridcast

**Every day, Gridcast predicts how much electricity five US power grids will need tomorrow, then scores itself in public against the grid operators' own forecasts.**

It covers PJM, MISO, ERCOT, NYISO and ISO New England. PJM includes northern Virginia, home to one of the world's largest clusters of data centers.

## What it found

I replayed December 2025 to November 2026 one day at a time, giving the model only what it would have known each morning. The numbers are the average miss as a percentage of real demand, so lower is better.

| Grid | Gridcast alone | Operator, as published | Operator, corrected | The two blended |
|---|---|---|---|---|
| PJM | 2.25% | 3.50% | 2.32% | **1.89%** |
| MISO | 2.03% | 2.54% | 1.58% | **1.49%** |
| ERCOT | 2.06% | 1.79% | 1.80% | **1.61%** |
| NYISO | 2.77% | 2.71% | 1.97% | **1.91%** |
| ISO New England | 3.43% | 3.10% | 2.84% | **2.40%** |

- **Gridcast alone does not beat most operators.** It roughly ties PJM and trails the other four. They forecast for a living.
- **Blending it with the operator's forecast beats the operator on all five grids**, cutting the error by 3% (NYISO) to 19% (PJM). Gridcast knows something the operators' forecasts don't. For every grid, the 95% range for the improvement stays above zero.
- **PJM's public forecast is stamped one hour early.** In every quarter since 2021 it fits real demand much better after moving it an hour later. Anyone comparing against the raw numbers would credit their model with a win that is really a timestamp problem. Gridcast corrects it, and shows both.

"Corrected" means fixing that hour and removing each operator's steady lean over the previous four weeks. Some operators measure demand slightly differently from the public figures, and beating that offset is not skill.

### Against the textbook methods

| Method | PJM | MISO | ERCOT | NYISO | ISO New England |
|---|---|---|---|---|---|
| **Gridcast** | **2.25%** | **2.03%** | **2.06%** | **2.77%** | **3.43%** |
| VARX (with weather) | 3.94% | 3.26% | 4.01% | 5.23% | 6.94% |
| SARIMAX (with weather) | 5.85% | 5.17% | 4.78% | 6.85% | 7.74% |
| Autoregression (AR) | 6.56% | 5.27% | 5.41% | 7.53% | 8.94% |
| SARIMA | 7.05% | 5.48% | 5.67% | 7.43% | 8.82% |
| VAR | 6.96% | 5.78% | 5.76% | 7.71% | 9.21% |
| Same hour last week | 8.70% | 7.29% | 7.69% | 9.36% | 11.11% |
| ARIMA | 8.45% | 7.73% | 14.14% | 10.64% | 12.14% |
| Holt-Winters | 9.51% | 8.56% | 10.23% | 11.59% | 15.64% |
| Simple smoothing (SES) | 10.07% | 10.09% | 12.99% | 11.36% | 13.08% |
| ARMA | 12.01% | 10.59% | 11.14% | 13.55% | 14.97% |
| Moving average (MA) | 12.57% | 11.12% | 12.55% | 13.69% | 14.97% |

These use ordinary default settings, the same data and the same deadline. They are first attempts, not the best each family can do.

## How it works

1. **Demand:** hourly figures from the US Energy Information Administration (EIA).
2. **Weather:** two NOAA forecasts, GFS and HRRR, exactly as issued that morning. Using the weather that later happened would be cheating.
3. **Model:** a regression for each hour of the day, plus gradient-boosted trees (LightGBM), averaged. The regression handles record heat; the trees find subtler patterns.
4. **Forecast:** made after 14:00 UTC for the next day in the US, saved to `forecasts/`, and never changed. The code refuses to overwrite a forecast or to issue one after the day has begun.
5. **Score:** two days later, against real demand and the operator.
6. **Check:** look for rising errors, and compare the version on trial with the live one.

`tests/test_no_peeking.py` scrambles all data after the deadline and checks that the model's inputs do not move.

## How it is looked after

**Every model has a version.** `models/registry.json` lists each one with its settings and a dated history of changes. Each forecast file records the version that made it, the code commit, the package versions and a fingerprint of the data. A test retrains every version on a fixed slice of real data and fails if its forecast has changed.

**A new version has to earn its place.** It forecasts the same days beside the live one, in `trials/`. The two are compared only after 28, 56 and 84 scored days. To pass, the new one must be better with 98% confidence and no more than 10% worse on any grid. Then a person switches it on, under Actions, **Change the live model**. The old version keeps running beside it, and the page says so if going back looks wise.

**Alerts open by themselves.** After each run, Gridcast checks for:

- misses that are higher than normal over the last 7 scored days
- misses that are growing compared with the grid operator's
- forecasts that lean steadily high or low over the last 7
- forecasts that would fit better one hour earlier or later
- real demand that keeps leaving the likely range over the last 14
- a day that has no forecast

Each problem opens one GitHub issue, which closes when it ends. The inputs are checked too: weather or demand that is unusual for the season shows as a warning on the page.

The live forecast is always made and saved first. If the trial or a check breaks, the real forecast still goes out.

**The alarms and the trial rules were tested too.** The limits come from December 2024 to November 2025, and the alarms were then run on the following year, across all five grids:

- With nothing broken, they rang 14 times in the year.
- Forecasts made 5% too low were noticed within 14 scored days in 99 of 116 tries, and forecasts one hour late in 114 of 116.
- **Small faults are often missed.** Forecasts 3% too low were noticed within 14 days in only 48 of 116 tries.
- The margin on the one-hour check was widened after seeing false alarms on that same test year, so its count is a little flattering.

For the trial rules, a made-up model that was no better got through about 5% of the time. Version 2 would have passed from 242 of 282 start days in the year it was designed on, which also flatters it. Repeat these with `python -m gridcast.calibrate alarms` and `trial`.

### Version 2, now on trial

Average miss of each version alone, December 2024 to November 2025. Version 2 was designed on this year, so the live trial is the real test.

| Version | PJM | MISO | ERCOT | NYISO | ISO New England |
|---|---|---|---|---|---|
| v1 | 2.34% | 2.13% | 2.38% | 2.71% | 3.56% |
| v2 | 2.07% | 1.92% | 2.25% | 2.49% | 3.37% |

### Try a new idea

1. Add the setting to `RECIPE` in `gridcast/model.py`, switched off, so old versions stay the same.
2. Add the version to `models/registry.json` and run `python -m gridcast.calibrate score v3`.
3. If it beats the live version on the check year, set it as `beside`, with `beside_role` as `trial` and `beside_since` as today. Add a line to `history`, run the tests and push.

## Run it

You need Python 3.12 or newer and a free [EIA key](https://www.eia.gov/opendata/register.php).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                 # run the tests
python -m http.server -d docs    # then open http://localhost:8000

export EIA_API_KEY=your_key      # Windows PowerShell: $env:EIA_API_KEY="your_key"
python -m gridcast.daily         # 14:00 to 04:00 UTC: forecast tomorrow, score past days
```

To repeat the year-long test, run `python -m gridcast.backtest`, then add `--classics` for the textbook methods. Each takes roughly 15 to 30 minutes on four cores.

## Put it online

1. Push this folder to a public GitHub repository.
2. **Settings, Secrets and variables, Actions:** add a secret named `EIA_API_KEY`.
3. **Settings, Pages:** deploy from a branch, `main`, folder `/docs`.
4. **Actions, Daily forecast, Run workflow** to check it. After that it runs every day by itself.

## Ask it questions

The assistant part is an MCP server: a set of functions Claude can call. Every number in an answer comes from saved results, not from the AI's memory. Open this folder in VS Code or Claude Code with the environment above active, approve the `gridcast` server, and ask:

- "When will demand peak in PJM tomorrow, and how sure are you?"
- "Which grid is hardest to forecast?"
- "What happened in New England on 24 June 2026?"
- "Is the new model winning its trial?"

## Known limits

- The replay uses today's version of past demand figures, which may be cleaner than what was available at the time. The live record is the real test.
- The operators' forecasts for tomorrow reach the public data after Gridcast's is saved. They may have used later information, and the blend can only be worked out afterwards.
- The likely range should hold real demand 80% of the time. In the test year it held it 78% to 87% of the time, depending on the grid.
- The blend's gain is small for NYISO and MISO, where the operators are already very good.
- PJM's hour correction is inferred from the data. I have not found it documented.

## Data credits

US Energy Information Administration, Form 930. History from [Catalyst Cooperative's PUDL](https://docs.catalyst.coop/pudl/). NOAA GFS and HRRR, processed by [dynamical.org](https://dynamical.org) (CC BY 4.0).
