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

`tests/test_no_peeking.py` scrambles all data after the deadline and checks that the model's inputs do not move.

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

## Known limits

- The replay uses today's version of past demand figures, which may be cleaner than what was available at the time. The live record is the real test.
- The operators' forecasts for tomorrow reach the public data after Gridcast's is saved. They may have used later information, and the blend can only be worked out afterwards.
- The likely range should hold real demand 80% of the time. In the test year it held it 78% to 87% of the time, depending on the grid.
- The blend's gain is small for NYISO and MISO, where the operators are already very good.
- PJM's hour correction is inferred from the data. I have not found it documented.

## Data credits

US Energy Information Administration, Form 930. History from [Catalyst Cooperative's PUDL](https://docs.catalyst.coop/pudl/). NOAA GFS and HRRR, processed by [dynamical.org](https://dynamical.org) (CC BY 4.0).
