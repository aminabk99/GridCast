"""What the model is allowed to know when it forecasts tomorrow.

The rule: a forecast for local day D is issued at 14:00 UTC on day D-1. It may use
demand up to the hour ending 12:00 UTC that day, and the 06:00 UTC weather run.
Everything in `build` respects that cutoff, and tests/test_no_peeking.py proves it by
scrambling later data and checking that nothing changes.
"""

import holidays
import numpy as np
import pandas as pd

from .demand import local_day

LAST_DEMAND_HOUR_UTC = 12
_US = holidays.US(years=range(2020, 2036))
_MAJOR = ("New Year", "Memorial", "Independence", "Labor", "Thanksgiving", "Christmas")
_BIG = {pd.Timestamp(d) for d, n in _US.items() if any(m in n for m in _MAJOR)}


def _day_type(day):
    """0 to 6 for weekdays, 7 for a major holiday, 8 for the day after Thanksgiving."""
    if day in _BIG:
        return 7
    if day.month == 11 and day.day_of_week == 4 and (day - pd.Timedelta(days=1)) in _BIG:
        return 8
    return day.day_of_week


def build(demand: pd.Series, weather: pd.DataFrame, tz: str, days) -> pd.DataFrame:
    """One row per hour of each local day in `days`.

    demand: hourly, indexed by hour-ending UTC. weather: one grid's rows from weather.load.
    """
    days = pd.DatetimeIndex(days)
    hours = pd.date_range(days.min(), days.max() + pd.Timedelta(days=2), freq="h")
    day, hour = local_day(hours, tz)
    f = pd.DataFrame({"hour_utc": hours, "day": day, "hour": hour})
    f = f[f.day.isin(days)].reset_index(drop=True)
    f["issue_date"] = f.day - pd.Timedelta(days=1)

    # Calendar
    kinds = {d: _day_type(d) for d in days}
    f["day_type"] = f.day.map(kinds)
    f["yesterday_holiday"] = (f.day - pd.Timedelta(days=1)).isin(_BIG).astype(int)
    f["tomorrow_holiday"] = (f.day + pd.Timedelta(days=1)).isin(_BIG).astype(int)
    f["season_sin"] = np.sin(2 * np.pi * f.day.dt.day_of_year / 365.25)
    f["season_cos"] = np.cos(2 * np.pi * f.day.dt.day_of_year / 365.25)

    # Demand known at the cutoff
    cutoff = f.issue_date + pd.Timedelta(hours=LAST_DEMAND_HOUR_UTC)
    def at(hours):  # a demand reading, only if it is before the cutoff
        v = demand.reindex(pd.DatetimeIndex(hours)).values
        return np.where(hours <= cutoff, v, np.nan)

    trailing = demand.rolling(28 * 24, min_periods=14 * 24).mean()
    f["level"] = trailing.reindex(pd.DatetimeIndex(cutoff)).values
    for lag in (2, 3, 7, 14):
        f[f"demand_{lag}d"] = at(f.hour_utc - pd.Timedelta(days=lag)) / f.level
    f["demand_1d_if_known"] = at(f.hour_utc - pd.Timedelta(days=1)) / f.level
    last_day = demand.rolling(24, min_periods=18).mean()
    f["last_24h"] = last_day.reindex(pd.DatetimeIndex(cutoff)).values / f.level
    f["same_24h_last_week"] = (
        last_day.reindex(pd.DatetimeIndex(cutoff - pd.Timedelta(days=7))).values / f.level
    )
    last6 = demand.rolling(6, min_periods=4).mean()
    f["last_6h_vs_day_before"] = (
        last6.reindex(pd.DatetimeIndex(cutoff)).values
        / last6.reindex(pd.DatetimeIndex(cutoff - pd.Timedelta(days=1))).values
    )

    # Weather, as forecast that morning
    w = weather.set_index(["issue_date", "valid_utc"])[["temp", "rh", "solar"]].sort_index()

    def forecast(issue, valid):
        return w.reindex(pd.MultiIndex.from_arrays([issue, valid])).reset_index(drop=True)

    now = forecast(f.issue_date, f.hour_utc)
    f["temp"], f["rh"], f["solar"] = now.temp, now.rh, now.solar
    f["dew_point"] = _dew_point(now.temp, now.rh)
    before = forecast(f.issue_date, f.hour_utc - pd.Timedelta(hours=1))
    f["temp_1h_before"] = before.temp
    for hrs in (3, 6, 12, 24):
        past = [forecast(f.issue_date, f.hour_utc - pd.Timedelta(hours=h)).temp for h in range(hrs)]
        f[f"temp_mean_{hrs}h"] = pd.concat(past, axis=1).mean(axis=1)
    by_day = f.groupby("day")
    f["temp_day_max"], f["temp_day_min"] = by_day.temp.transform("max"), by_day.temp.transform("min")
    f["solar_day"] = by_day.solar.transform("mean")
    for lag in (1, 2, 7):
        gap = pd.Timedelta(days=lag)
        then = forecast(f.issue_date - gap, f.hour_utc - gap)
        f[f"temp_change_{lag}d"] = f.temp - then.temp
        f[f"solar_change_{lag}d"] = f.solar - then.solar
        f[f"dew_change_{lag}d"] = f.dew_point - _dew_point(then.temp, then.rh)
        if lag <= 2:  # buildings stay warm: how hot were the days before?
            f[f"temp_day_{lag}ago"] = then.temp.groupby(f.day).transform("mean")
    return f


def _dew_point(temp_c, rh):
    g = np.log(rh.clip(lower=1) / 100) + 17.625 * temp_c / (243.04 + temp_c)
    return 243.04 * g / (17.625 - g)


NOT_FEATURES = {"hour_utc", "day", "issue_date", "level"}


def columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if c not in NOT_FEATURES and c != "demand"]
