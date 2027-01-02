"""Replay a full year, one month at a time, as if each forecast were live.

Choices about the model were made on December 2024 to November 2025. The test year
starts December 2025 and was scored once, after those choices were fixed.

    python -m gridcast.backtest              # our model against the operators
    python -m gridcast.backtest --classics   # then the textbook methods, on the same hours
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import classics, demand, features, score, versions, weather
from .grids import GRIDS
from .model import Forecaster, add_regression, prepare

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "data", ROOT / "results"
FIRST_DAY = "2021-06-15"  # leaves six weeks to warm up the four-week averages
CHECK_YEAR = ("2024-12-01", "2025-11-30")
TEST_YEAR = ("2025-12-01", "2026-11-30")


def make_table(code: str, last_day, history=None, wx=None) -> pd.DataFrame:
    """Features, real demand and the operator's forecasts for one grid."""
    h = (history or demand.load(DATA / "demand.parquet"))[code]
    w = wx if wx is not None else weather.load(DATA / "gfs.parquet", DATA / "hrrr.parquet")
    t = features.build(h.demand, w[w.grid == code], GRIDS[code].tz, pd.date_range(FIRST_DAY, last_day))
    for column in ("demand", "operator_raw", "operator"):
        t[column] = h[column].reindex(t.hour_utc).values
    t["operator_fair"] = t.operator * score.bias_correction(h.operator, h.demand, t.issue_date)
    return add_regression(t)


def combine(ours, operator_fair, weight):
    """Our forecast and the operator's, blended. `weight` is our share."""
    return np.exp(weight * np.log(ours) + (1 - weight) * np.log(operator_fair))


def best_weight(rows: pd.DataFrame) -> float:
    """The blend with the lowest error in the check year, to the nearest 5%."""
    r = rows.dropna(subset=["demand", "ours", "operator_fair"])
    options = np.arange(0, 1.01, 0.05)
    errors = [score.mape(combine(r.ours, r.operator_fair, w), r.demand) for w in options]
    return round(float(options[int(np.argmin(errors))]), 2)


OPERATOR = ["operator_raw", "operator", "operator_fair"]


def walk_forward(code: str, recipe=None, last_day=TEST_YEAR[1]) -> pd.DataFrame:
    """Refit at the start of each month on earlier days only, then forecast the month."""
    recipe = recipe or {}
    table = prepare(make_table(code, last_day), recipe)
    inputs, out = table.drop(columns=OPERATOR), []
    for month in pd.date_range(CHECK_YEAR[0], last_day, freq="MS"):
        # The first forecast of the month is issued the day before, when that day is unfinished.
        train = inputs[inputs.day < month - pd.Timedelta(days=1)]
        test = inputs[(inputs.day >= month) & (inputs.day < month + pd.offsets.MonthBegin(1))]
        rows = table.loc[test.index, ["hour_utc", "day", "hour", "demand", *OPERATOR]].copy()
        rows["ours"] = Forecaster(recipe, threads=1).fit(train).predict(test)
        out.append(rows)
    return pd.concat(out).assign(grid=code)


def spread(rows: pd.DataFrame) -> pd.DataFrame:
    """How far real demand landed from our forecast in the check year: the middle 80%."""
    ratio = (rows.demand / rows.ours).groupby([rows.grid, rows.hour])
    return ratio.quantile([0.1, 0.9]).unstack().rename(columns={0.1: "low", 0.9: "high"}).reset_index()


def summarise(rows: pd.DataFrame) -> dict:
    """Scores on hours where everyone has a number, so nobody gets an easier test."""
    out = {}
    for code, r in rows.groupby("grid"):
        r = r.dropna(subset=["demand", "ours", *OPERATOR])
        daily = pd.DataFrame(
            {k: ((r[k] - r.demand).abs() / r.demand * 100).groupby(r.day).mean()
             for k in ["ours", "combined", *OPERATOR]}
        )
        gain = {k: [round(x, 2) for x in score.beats(daily[k], daily.operator_fair)] for k in ("ours", "combined")}
        peak = r.loc[r.groupby("day").demand.idxmax()]
        out[code] = {
            "hours": len(r), "days": len(daily),
            **{k: round(score.mape(r[k], r.demand), 2) for k in ["ours", "combined", *OPERATOR]},
            "days_won_vs_raw": int((daily.ours < daily.operator_raw).sum()),
            "days_won_vs_fair": int((daily.ours < daily.operator_fair).sum()),
            "days_combined_won_vs_fair": int((daily.combined < daily.operator_fair).sum()),
            "gain_vs_fair_95": gain["ours"],
            "combined_gain_vs_fair_95": gain["combined"],
            "peak_hour_error_ours": round(score.mape(peak.ours, peak.demand), 2),
            "peak_hour_error_operator_fair": round(score.mape(peak.operator_fair, peak.demand), 2),
            "inside_range_pct": round(float(((r.demand >= r.low) & (r.demand <= r.high)).mean() * 100), 1),
        }
    return out


def _classic(job):
    code, start, end = job
    h = demand.load(DATA / "demand.parquet")[code].demand
    return classics.one_grid(h, make_table(code, end), pd.date_range(start, end)).assign(grid=code)


def run_classics(ours: pd.DataFrame, workers: int) -> dict:
    """Error of each textbook method on exactly the hours used to score our model."""
    months = pd.date_range(*TEST_YEAR, freq="MS")
    jobs = [(g, m, m + pd.offsets.MonthEnd(0)) for m in months for g in GRIDS]
    with ProcessPoolExecutor(workers) as pool:
        single = pd.concat(pool.map(_classic, jobs))
    single = single.melt(["hour_utc", "day", "grid"], var_name="method")
    history = demand.load(DATA / "demand.parquet")
    joint = classics.all_grids(
        pd.DataFrame({g: history[g].demand for g in GRIDS}),
        {g: classics.exogenous(make_table(g, TEST_YEAR[1])) for g in GRIDS},
        pd.date_range(*TEST_YEAR),
    )
    ours = ours.dropna(subset=["demand", "ours", *OPERATOR])
    m = pd.concat([single, joint]).merge(ours[["grid", "hour_utc", "day", "demand"]], on=["grid", "hour_utc", "day"])
    err = (m.value - m.demand).abs() / m.demand * 100
    return err.groupby([m.grid, m.method]).mean().round(2).unstack(0).to_dict()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classics", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "backtest.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    if a.classics:
        saved = pd.read_parquet(RESULTS / "backtest_hourly.parquet")
        summary["classics"] = run_classics(saved, a.workers)
        path.write_text(json.dumps(summary, indent=1))
        print(pd.DataFrame(summary["classics"]).to_string())
        return
    with ProcessPoolExecutor(a.workers) as pool:
        rows = pd.concat(pool.map(walk_forward, GRIDS), ignore_index=True)
    check = rows[rows.day <= CHECK_YEAR[1]]
    test = rows[rows.day >= TEST_YEAR[0]]
    bands = spread(check)
    test = test.merge(bands, on=["grid", "hour"])
    test["low"], test["high"] = test.low * test.ours, test.high * test.ours
    weights = {g: best_weight(r) for g, r in check.groupby("grid")}
    test["combined"] = combine(test.ours, test.operator_fair, test.grid.map(weights))
    test = test.sort_values(["grid", "hour_utc"]).reset_index(drop=True)
    numbers = test.select_dtypes("number").columns
    test[numbers] = test[numbers].round(1)
    test.to_parquet(RESULTS / "backtest_hourly.parquet")
    bands.round(4).to_csv(versions.MODELS / "v1" / "ranges.csv", index=False)
    summary |= {"test_year": TEST_YEAR, "our_share_of_combined": weights,
                "check_year": {g: {k: round(score.mape(r[k], r.demand), 2) for k in ("ours", "operator_fair")}
                               for g, r in check.dropna().groupby("grid")},
                "grids": summarise(test)}
    path.write_text(json.dumps(summary, indent=1))
    print(pd.DataFrame(summary["grids"]).to_string())


if __name__ == "__main__":
    main()
