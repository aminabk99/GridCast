"""Score versions on the check year, then test the alarms and the trial rules themselves.

    python -m gridcast.calibrate score v2   # refit monthly over the check year, write its card
    python -m gridcast.calibrate alarms     # limits come from the check year, tested on the next
    python -m gridcast.calibrate trial      # how often would the trial pick the right version?

`score` takes about four minutes per version on four cores. The others take under a minute.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # four workers sharing four cores
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd

from . import monitor, score, versions
from .backtest import CHECK_YEAR, RESULTS, TEST_YEAR, best_weight, combine, make_table, spread, walk_forward
from .grids import GRIDS


def with_range(rows: pd.DataFrame, bands: pd.DataFrame) -> pd.DataFrame:
    r = rows.merge(bands, on=["grid", "hour"])
    return r.assign(low=r.low * r.ours, high=r.high * r.ours)


# ---- score

def replay_check_year(name: str, workers=4) -> pd.DataFrame:
    recipe = versions.load()["versions"][name]["recipe"]
    with ProcessPoolExecutor(workers) as pool:
        rows = pd.concat(pool.map(walk_forward, GRIDS, repeat(recipe), repeat(CHECK_YEAR[1])), ignore_index=True)
    return rows[["grid", "day", "hour", "hour_utc", "demand", "ours", "operator_fair"]].round({"ours": 1, "operator_fair": 1})


def write_card(name: str):
    """Scores, blend share, likely range and alarm limits, all from the saved check year."""
    folder = versions.MODELS / name
    rows = pd.read_parquet(folder / "check_year.parquet")
    if not (folder / "ranges.csv").exists():
        spread(rows).round(4).to_csv(folder / "ranges.csv", index=False)
    full = rows.dropna(subset=["demand", "ours", "operator_fair"])
    share = {g: best_weight(r) for g, r in full.groupby("grid")}
    full = full.assign(combined=combine(full.ours, full.operator_fair, full.grid.map(share)))
    daily = monitor.measure(with_range(rows, versions.ranges(name)))
    card = {
        "version": name, "recipe": versions.load()["versions"][name]["recipe"], "check_year": CHECK_YEAR,
        "scores": {g: {k: round(score.mape(r[k], r.demand), 2) for k in ("ours", "combined", "operator_fair")}
                   for g, r in full.groupby("grid")},
        "share_of_blend": share,
        "limits": {g: monitor.limits(d) for g, d in daily.groupby("grid")},
    }
    (folder / "card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(name, json.dumps(card["scores"]))


def score_version(name: str):
    folder = versions.MODELS / name
    folder.mkdir(parents=True, exist_ok=True)
    replay_check_year(name).to_parquet(folder / "check_year.parquet")
    write_card(name)


# ---- alarms

def _input_shifts(code: str) -> pd.DataFrame:
    table = make_table(code, TEST_YEAR[1])
    days = pd.date_range(CHECK_YEAR[0], TEST_YEAR[1])
    return pd.DataFrame([monitor.input_shift(table, d) for d in days], index=days).assign(grid=code)


def episodes(high: pd.Series) -> int:
    """Separate alarms, counting a run of bad days as one."""
    return int((high & ~high.shift(fill_value=False)).sum())


def any_high(days: pd.DataFrame, limit: dict) -> pd.Series:
    s = monitor.signals(days)
    return pd.concat([s[c].map(lambda v, c=c: monitor.state(c, v, limit[c]) == "high") for c in s], axis=1).any(axis=1)


def days_to_notice(rows: pd.DataFrame, limit: dict, fault, every=14, patience=28) -> list:
    """Break the forecast from a given day on, and count scored days until any check goes high."""
    clean, broken = monitor.measure(rows), monitor.measure(fault(rows))
    days, waits = sorted(clean.day.unique()), []
    for i in range(14, len(days) - patience, every):
        mixed = pd.concat([clean[clean.day < days[i]], broken[broken.day >= days[i]]])
        mixed = mixed[(mixed.day >= days[i - 14]) & (mixed.day < days[i + patience])]
        high = any_high(mixed, limit)
        if high.iloc[13]:
            continue  # an alert was already open, so this start says nothing
        hit = np.flatnonzero(high.values[14:])
        waits.append(int(hit[0]) + 1 if len(hit) else None)
    return waits


def _times(factor):
    return lambda r: r.assign(ours=r.ours * factor, low=r.low * factor, high=r.high * factor)


def _hour_late(r):
    """A clock mistake: every forecast lands one hour late."""
    r = r.sort_values(["grid", "hour_utc"])
    return r.assign(**{c: r.groupby("grid")[c].shift(1) for c in ("ours", "low", "high")})


FAULTS = {"forecasts 3% too low": _times(0.97), "forecasts 5% too low": _times(0.95),
          "forecasts one hour late": _hour_late}  # the first two are what an unseen jump in demand looks like


def test_alarms(workers=4):
    limit = versions.card("v1")["limits"]
    rows = pd.read_parquet(RESULTS / "backtest_hourly.parquet")  # version 1, the year after the limits were set
    out = {"limits_from": CHECK_YEAR, "tested_on": TEST_YEAR, "false_alarms": {}, "faults": {}}
    for code, r in rows.groupby("grid"):
        s = monitor.signals(monitor.measure(r))
        out["false_alarms"][code] = {c: episodes(s[c].map(lambda v, c=c: monitor.state(c, v, limit[code][c]) == "high")) for c in s}
    for name, fault in FAULTS.items():
        waits = [w for code, r in rows.groupby("grid") for w in days_to_notice(r, limit[code], fault)]
        found = [w for w in waits if w]
        out["faults"][name] = {"tries": len(waits), "noticed_within_14_days": sum(w <= 14 for w in found),
                               "noticed_within_28_days": len(found), "median_scored_days": float(np.median(found)) if found else None}
    with ProcessPoolExecutor(workers) as pool:
        shifts = pd.concat(pool.map(_input_shifts, GRIDS))
    past, later = shifts[shifts.index <= CHECK_YEAR[1]], shifts[shifts.index >= TEST_YEAR[0]]
    top = past.groupby("grid").quantile(0.99).round(2)
    out["unusual_input_days_pct"] = {
        g: {c: round(float((later[later.grid == g][c] > top.at[g, c]).mean() * 100), 1) for c in top} for g in GRIDS}
    (RESULTS / "input_limits.json").write_text(json.dumps(top.to_dict("index"), indent=1) + "\n")
    (RESULTS / "alarm_test.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ---- trial

def _wide(name):
    rows = pd.read_parquet(versions.MODELS / name / "check_year.parquet")
    d = monitor.measure(with_range(rows, versions.ranges(name)))
    return d.pivot(index="day", columns="grid", values="ours")


def test_trial(new="v2", old="v1", draws=2000):
    """Run the trial from every possible start day, then again with the real difference removed."""
    a, b = (t.dropna() for t in (_wide(new), _wide(old)))
    days = a.index.intersection(b.index)
    a, b, last = a.loc[days], b.loc[days], versions.LOOKS[-1]
    verdicts = [versions.judge(a.iloc[i:i + last], b.iloc[i:i + last]) for i in range(len(days) - last + 1)]
    won = [v.get("looked_at") for v in verdicts if v["verdict"] == "passed"]
    # An equally good model: same week-to-week ups and downs, but each week's winner is a coin toss.
    rng, lucky = np.random.default_rng(0), 0
    for _ in range(draws):
        i = rng.integers(0, len(days) - last + 1)
        x, y = a.iloc[i:i + last].values, b.iloc[i:i + last].values
        swap = np.repeat(rng.integers(0, 2, last // 7), 7).astype(bool)[:, None]
        lucky += versions.judge(pd.DataFrame(np.where(swap, y, x)), pd.DataFrame(np.where(swap, x, y)))["verdict"] == "passed"
    out = {"new": new, "old": old, "starts": len(verdicts), "passed": len(won),
           "passed_at": {str(n): won.count(n) for n in versions.LOOKS},
           "equal_model_passed_pct": round(100 * lucky / draws, 1)}
    (RESULTS / "trial_test.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["score", "alarms", "trial"])
    p.add_argument("versions", nargs="*")
    a = p.parse_args()
    if a.action == "score":
        for name in a.versions:
            score_version(name)
    elif a.action == "alarms":
        test_alarms()
    else:
        test_trial()


if __name__ == "__main__":
    main()
