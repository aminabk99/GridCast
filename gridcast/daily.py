"""The live run: forecast tomorrow, score past forecasts, update the website's data.

    python -m gridcast.daily

Needs EIA_API_KEY. Run it between 14:00 and 04:00 UTC (scheduled in .github/workflows).
Forecast files are written once and never changed, and git records when each was
added, so anyone can check that a forecast came before the day it describes.

The live version is forecast and saved first. The version running beside it, and the health
checks, come after, and a failure in either is reported without stopping the real forecast.
"""

import argparse
import hashlib
import json
import os
from importlib.metadata import version as installed
from pathlib import Path

import numpy as np
import pandas as pd

from . import demand, monitor, score, versions, weather
from .backtest import DATA, RESULTS, ROOT, combine, make_table
from .demand import local_day
from .grids import GRIDS
from .model import Forecaster, prepare

FORECASTS, TRIALS, SITE = ROOT / "forecasts", ROOT / "trials", ROOT / "docs"
DAY_STARTS_UTC = 4  # midnight in New York, in summer: the earliest any grid's day begins
HEALTH = ("lean", "inside", "on_time", "if_earlier", "if_later")
SETTLE_DAYS = 2  # operators revise their numbers, so wait before scoring


class TooLate(Exception):
    """The day has already begun somewhere, so this would not be a forecast."""


class TooEarly(Exception):
    """The inputs for the next forecast are not complete yet."""


def target_day(now: pd.Timestamp) -> pd.Timestamp:
    """The next day to begin in New York. Refuses to run before the inputs exist.

    GitHub can start a scheduled run many hours late. Just after midnight UTC it is still the
    evening before in the US, so the forecast is still made in advance, from the same inputs.
    """
    if now.hour < DAY_STARTS_UTC:
        return now.normalize()
    if now.hour < 14:
        raise TooEarly(f"Run after 14:00 UTC, when the inputs are complete (now {now:%H:%M}).")
    return now.normalize() + pd.Timedelta(days=1)


def recent_demand(now, fetch=demand.from_eia) -> pd.DataFrame:
    """Committed history plus everything EIA has published since, overlapping two weeks."""
    old = pd.read_parquet(DATA / "demand.parquet")
    known = old.dropna(subset=["demand"]).groupby("grid").hour_utc.max().min()
    new = fetch(known - pd.Timedelta(days=14), now + pd.Timedelta(days=2))
    check_overlap(old, new)
    return demand.merge(old, new)


def check_overlap(old: pd.DataFrame, new: pd.DataFrame):
    """Stop if the two sources disagree, for example over time zones."""
    both = old.merge(new, on=["grid", "hour_utc"], suffixes=("_old", "_new"))
    for code in GRIDS:
        b = both[both.grid == code].dropna(subset=["demand_old", "demand_new"])
        if len(b) < 48:
            raise RuntimeError(f"{code}: EIA returned too few hours to compare with history")
        gap = ((b.demand_new - b.demand_old).abs() / b.demand_old).median()
        if gap > 0.01:
            raise RuntimeError(f"{code}: EIA's recent hours differ from history by {gap:.1%}")


def made_with(tables: dict) -> dict:
    """What it would take to make this forecast again: the code, the packages and the data."""
    data = hashlib.sha256()
    for code in sorted(tables):
        data.update(pd.util.hash_pandas_object(tables[code], index=False).values.tobytes())
    return {"commit": os.environ.get("GITHUB_SHA"), "data_sha256": data.hexdigest()[:16],
            **{name: installed(name) for name in ("lightgbm", "numpy", "pandas", "holidays")}}


def make_tables(day, history, wx) -> dict:
    """Inputs for every grid. The operators' forecasts are dropped: no version may see them."""
    return {code: make_table(code, day, history, wx).drop(columns=["operator_raw", "operator", "operator_fair"])
            for code in GRIDS}


def issue(day, now, tables: dict, name: str) -> dict:
    """Train one version on everything known and forecast `day` for every grid."""
    first_hour = day + pd.Timedelta(hours=DAY_STARTS_UTC)
    if now >= first_hour:
        raise TooLate(f"{day:%Y-%m-%d} has already started.")
    recipe, ranges, grids = versions.load()["versions"][name]["recipe"], versions.ranges(name), {}
    for code in GRIDS:
        t = prepare(tables[code], recipe)
        train, ahead = t[t.day < day - pd.Timedelta(days=1)], t[t.day == day]
        if ahead[["temp", "level", "demand_7d", "last_24h"]].isna().any().any():
            raise RuntimeError(f"{code}: weather or recent demand is missing for {day:%Y-%m-%d}")
        p = Forecaster(recipe).fit(train).predict(ahead)
        r = ranges[ranges.grid == code].set_index("hour").loc[ahead.hour]
        grids[code] = {
            "hour_utc": [f"{h:%Y-%m-%dT%H:%MZ}" for h in ahead.hour_utc],
            "local_hour": ahead.hour.tolist(),
            "forecast": np.rint(p).astype(int).tolist(),
            "low": np.rint(p * r.low.values).astype(int).tolist(),
            "high": np.rint(p * r.high.values).astype(int).tolist(),
            "temp_c": ahead.temp.round(1).tolist(),
        }
    return {"day": f"{day:%Y-%m-%d}", "issued_at": f"{now:%Y-%m-%dT%H:%MZ}", "version": name,
            "made_with": made_with(tables), "grids": grids}


def write_once(forecast: dict, folder: Path | None = None) -> Path:
    path = (folder or FORECASTS) / f"{forecast['day']}.json"
    path.parent.mkdir(exist_ok=True)
    with open(path, "x") as f:  # "x" refuses to replace an existing forecast
        json.dump(forecast, f)
    return path


def clock() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def optional(what: str, job):
    """Run something the real forecast does not depend on. A failure is printed, not raised."""
    try:
        return job()
    except Exception as err:
        print(f"::warning::{what} failed: {type(err).__name__}: {err}")


def check_inputs(day, tables: dict) -> dict:
    limit = json.loads((RESULTS / "input_limits.json").read_text())
    return {code: monitor.input_states(monitor.input_shift(t, day), limit[code]) for code, t in tables.items()}


def compare(history, now, folder: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every issued forecast beside real demand: hourly rows, and daily errors once settled."""
    hourly, daily = [], []
    for path in sorted((folder or FORECASTS).glob("*.json")):
        f = json.loads(path.read_text())
        name = f.get("version", "v1")  # the first forecasts were made before versions had names
        share = versions.card(name)["share_of_blend"]
        day = pd.Timestamp(f["day"])
        for code, g in f["grids"].items():
            hours = pd.DatetimeIndex(pd.to_datetime(g["hour_utc"])).tz_localize(None)
            h = history[code]
            correction = score.bias_correction(h.operator, h.demand, [day - pd.Timedelta(days=1)])[0]
            r = pd.DataFrame({"grid": code, "day": f["day"], "version": name, "hour_utc": hours,
                              "local_hour": g["local_hour"], "ours": g["forecast"],
                              "low": g["low"], "high": g["high"]})
            for c in ("demand", "operator_raw", "operator"):
                r[c] = h[c].reindex(hours).values
            r["operator_fair"] = r.operator * correction
            r["combined"] = combine(r.ours, r.operator_fair, share[code])
            hourly.append(r)
            full = r.dropna()
            settled = now.normalize() >= day + pd.Timedelta(days=SETTLE_DAYS)
            if settled and len(full) >= 20:
                health = monitor.measure(full).iloc[0]
                daily.append({"grid": code, "day": f["day"], "version": name, "hours": len(full), **{
                    k: round(score.mape(full[k], full.demand), 2)
                    for k in ("ours", "combined", "operator_raw", "operator", "operator_fair")},
                    **{k: round(float(health[k]), 2) for k in HEALTH}})
    empty = pd.DataFrame(columns=["grid", "day", "version", *HEALTH, "ours", "combined", "operator_raw", "operator", "operator_fair"])
    return (pd.concat(hourly, ignore_index=True) if hourly else empty.copy(),
            pd.DataFrame(daily) if daily else empty)


def _numbers(series):
    return [None if pd.isna(v) else int(round(v)) for v in series]


def site_data(hourly, daily, now) -> dict:
    """Everything the web page shows, in one file."""
    backtest = json.loads((RESULTS / "backtest.json").read_text())
    test = pd.read_parquet(RESULTS / "backtest_hourly.parquet")
    out = {"updated_at": f"{now:%Y-%m-%dT%H:%MZ}", "test_year": backtest["test_year"],
           "classics": backtest.get("classics", {}),
           "share": backtest["our_share_of_combined"], "grids": {}}
    lines = ["demand", "ours", "combined", "low", "high", "operator_fair"]
    for code, g in GRIDS.items():
        live = hourly[hourly.grid == code]
        last = test[(test.grid == code) & (test.day > test.day.max() - pd.Timedelta(days=14))]
        source = live[live.day >= f"{now - pd.Timedelta(days=14):%Y-%m-%d}"] if len(live) else last
        _, hour = local_day(pd.DatetimeIndex(source.hour_utc), g.tz)
        out["grids"][code] = {
            "name": g.name, "region": g.region, "backtest": backtest["grids"][code],
            "live": daily[daily.grid == code].drop(columns="grid").to_dict("records"),
            "chart": {"is_live": bool(len(live)),
                      "day": [str(d)[:10] for d in source.day], "hour": hour.tolist(),
                      **{k: _numbers(source[k]) for k in lines}},
        }
    return out


def model_data(registry: dict) -> dict:
    """The version history the page shows."""
    return {"live": registry["live"], "beside": registry["beside"], "history": registry["history"],
            "versions": {name: {k: v[k] for k in ("made", "summary")} | {"scores": versions.card(name)["scores"]}
                         for name, v in registry["versions"].items()}}


def publish(history, now, inputs=None):
    """Write docs/data.json. Inputs are only checked when a forecast is made, so keep the last ones."""
    SITE.mkdir(exist_ok=True)
    path = SITE / "data.json"
    before = json.loads(path.read_text()).get("health") or {} if path.exists() else {}
    if inputs is None:
        inputs = {code: g["inputs"] for code, g in before.get("grids", {}).items()}
    hourly, daily = compare(history, now)
    data = site_data(hourly, daily, now)

    def health():
        _, beside = compare(history, now, TRIALS)
        issued = [p.stem for p in FORECASTS.glob("*.json")]
        both = pd.concat([daily, beside], ignore_index=True).drop_duplicates(["grid", "day", "version"])
        return monitor.report(both, versions.load(), inputs, issued, now)

    data["models"] = model_data(versions.load())
    data["health"] = optional("The health check", health)
    data["models"]["trial"] = data["health"] and data["health"].pop("trial")
    path.write_text(json.dumps(data))
    return daily


def make_forecasts(day, history, todo, cache):
    """Fetch the weather, then forecast with each version in `todo`, the live one first."""
    for name, source in (("gfs", weather.GFS), ("hrrr", weather.HRRR)):
        base = pd.read_parquet(DATA / f"{name}.parquet")
        base.to_parquet(cache / f"{name}.parquet")
        weather.update(cache / f"{name}.parquet", base.issue_date.max(), day - pd.Timedelta(days=1), source)
    tables = make_tables(day, history, weather.load(cache / "gfs.parquet", cache / "hrrr.parquet"))

    def one(name, folder):
        # The clock is read again each time: training and downloads take a few minutes.
        print("wrote", write_once(issue(day, clock(), tables, name), folder))

    for name, folder in todo:
        if folder == FORECASTS:
            one(name, folder)
        else:
            optional(f"The {name} trial forecast", lambda: one(name, folder))
    return optional("The input check", lambda: check_inputs(day, tables))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--site-only", action="store_true", help="rebuild docs/data.json from saved data, no key needed")
    a = p.parse_args()
    now = clock()
    if a.site_only:
        publish(demand.load(DATA / "demand.parquet"), now)
        return
    try:
        day = target_day(now)
    except TooEarly as wait:  # a run that GitHub started on time; a later one does the work
        print(wait)
        return
    merged = recent_demand(now)
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    merged.to_parquet(cache / "demand.parquet")
    history, inputs = demand.load(cache / "demand.parquet"), None
    beside, file = versions.load()["beside"], f"{day:%Y-%m-%d}.json"
    todo = [(versions.load()["live"], FORECASTS)] if not (FORECASTS / file).exists() else []
    if beside and not (TRIALS / file).exists():
        todo.append((beside, TRIALS))
    if not todo:
        print(f"{day:%Y-%m-%d} was already forecast; only updating scores.")
    elif todo[0][1] == FORECASTS:
        inputs = make_forecasts(day, history, todo, cache)
    else:
        inputs = optional("A second try at the trial forecast", lambda: make_forecasts(day, history, todo, cache))
    print(publish(history, now, inputs).tail(10).to_string())


if __name__ == "__main__":
    main()
