"""The live run: forecast tomorrow, score past forecasts, update the website's data.

    python -m gridcast.daily

Needs EIA_API_KEY. Run it between 14:00 and 04:00 UTC (scheduled in .github/workflows).
Forecast files are written once and never changed, and git records when each was
added, so anyone can check that a forecast came before the day it describes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import demand, score, weather
from .backtest import DATA, RESULTS, ROOT, combine, make_table
from .demand import local_day
from .grids import GRIDS
from .model import Forecaster

FORECASTS, SITE = ROOT / "forecasts", ROOT / "docs"
DAY_STARTS_UTC = 4  # midnight in New York, in summer: the earliest any grid's day begins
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


def issue(day, now, history, wx) -> dict:
    """Train on everything known and forecast `day` for every grid."""
    first_hour = day + pd.Timedelta(hours=DAY_STARTS_UTC)
    if now >= first_hour:
        raise TooLate(f"{day:%Y-%m-%d} has already started.")
    ranges = pd.read_csv(RESULTS / "ranges.csv")
    grids = {}
    for code, g in GRIDS.items():
        t = make_table(code, day, history, wx).drop(columns=["operator_raw", "operator", "operator_fair"])
        train, ahead = t[t.day < day - pd.Timedelta(days=1)], t[t.day == day]
        if ahead[["temp", "level", "demand_7d", "last_24h"]].isna().any().any():
            raise RuntimeError(f"{code}: weather or recent demand is missing for {day:%Y-%m-%d}")
        p = Forecaster(threads=0).fit(train).predict(ahead)
        r = ranges[ranges.grid == code].set_index("hour").loc[ahead.hour]
        grids[code] = {
            "hour_utc": [f"{h:%Y-%m-%dT%H:%MZ}" for h in ahead.hour_utc],
            "local_hour": ahead.hour.tolist(),
            "forecast": np.rint(p).astype(int).tolist(),
            "low": np.rint(p * r.low.values).astype(int).tolist(),
            "high": np.rint(p * r.high.values).astype(int).tolist(),
            "temp_c": ahead.temp.round(1).tolist(),
        }
    return {"day": f"{day:%Y-%m-%d}", "issued_at": f"{now:%Y-%m-%dT%H:%MZ}", "grids": grids}


def write_once(forecast: dict) -> Path:
    path = FORECASTS / f"{forecast['day']}.json"
    path.parent.mkdir(exist_ok=True)
    with open(path, "x") as f:  # "x" refuses to replace an existing forecast
        json.dump(forecast, f)
    return path


def compare(history, now) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every issued forecast beside real demand: hourly rows, and daily errors once settled."""
    share = json.loads((RESULTS / "backtest.json").read_text())["our_share_of_combined"]
    hourly, daily = [], []
    for path in sorted(FORECASTS.glob("*.json")):
        f = json.loads(path.read_text())
        day = pd.Timestamp(f["day"])
        for code, g in f["grids"].items():
            hours = pd.DatetimeIndex(pd.to_datetime(g["hour_utc"])).tz_localize(None)
            h = history[code]
            correction = score.bias_correction(h.operator, h.demand, [day - pd.Timedelta(days=1)])[0]
            r = pd.DataFrame({"grid": code, "day": f["day"], "hour_utc": hours,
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
                daily.append({"grid": code, "day": f["day"], "hours": len(full), **{
                    k: round(score.mape(full[k], full.demand), 2)
                    for k in ("ours", "combined", "operator_raw", "operator", "operator_fair")}})
    empty = pd.DataFrame(columns=["grid", "day", "ours", "combined", "operator_raw", "operator", "operator_fair"])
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


def publish(history, now):
    hourly, daily = compare(history, now)
    SITE.mkdir(exist_ok=True)
    (SITE / "data.json").write_text(json.dumps(site_data(hourly, daily, now)))
    return daily


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--site-only", action="store_true", help="rebuild docs/data.json from saved data, no key needed")
    a = p.parse_args()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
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
    history = demand.load(cache / "demand.parquet")
    if (FORECASTS / f"{day:%Y-%m-%d}.json").exists():
        print(f"{day:%Y-%m-%d} was already forecast; only updating scores.")
    else:
        for name, source in (("gfs", weather.GFS), ("hrrr", weather.HRRR)):
            base = pd.read_parquet(DATA / f"{name}.parquet")
            base.to_parquet(cache / f"{name}.parquet")
            weather.update(cache / f"{name}.parquet", base.issue_date.max(), day - pd.Timedelta(days=1), source)
        wx = weather.load(cache / "gfs.parquet", cache / "hrrr.parquet")
        # The clock is read again here: training and downloads take a few minutes.
        started = pd.Timestamp.now(tz="UTC").tz_localize(None)
        print("wrote", write_once(issue(day, started, history, wx)))
    print(publish(history, now).tail(10).to_string())


if __name__ == "__main__":
    main()
