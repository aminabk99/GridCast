"""Hourly demand and the grid operators' own day-ahead forecasts (EIA Form 930).

Times are UTC and mark the END of each hour, as EIA publishes them.

History comes from Catalyst Cooperative's PUDL copy on AWS (no key). It runs a few
weeks behind, so live runs add recent hours from EIA's own API (free key).
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .grids import GRIDS

PUDL_URL = (
    "https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/nightly/"
    "core_eia930__hourly_operations.parquet"
)
EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
START = "2021-04-01"
COLUMNS = ["grid", "hour_utc", "demand", "operator_raw"]


def clean(series: pd.Series) -> pd.Series:
    """Blank out impossible readings: zeros, and sudden spikes or drops of 40% or more."""
    s = series.where(series > 0)
    typical = s.rolling(5, center=True, min_periods=2).median()
    return s.where((s / typical - 1).abs() < 0.4)


def from_pudl(url=PUDL_URL) -> pd.DataFrame:
    d = pd.read_parquet(
        url,
        columns=["balancing_authority_code_eia", "datetime_utc",
                 "demand_adjusted_mwh", "demand_forecast_mwh"],
    )
    d.columns = COLUMNS
    d["grid"] = d["grid"].astype(str)
    d["hour_utc"] = d["hour_utc"].astype("datetime64[ns]")
    return d[d.grid.isin(GRIDS) & (d.hour_utc >= START)].reset_index(drop=True)


def parse_eia(rows: list[dict]) -> pd.DataFrame:
    """Turn EIA API rows (one per grid, hour and type) into our table."""
    d = pd.DataFrame(rows, columns=["period", "respondent", "type", "value"])
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["hour_utc"] = pd.to_datetime(d["period"], format="%Y-%m-%dT%H")
    w = d.pivot_table(index=["respondent", "hour_utc"], columns="type", values="value").reset_index()
    w = w.reindex(columns=["respondent", "hour_utc", "D", "DF"])
    w.columns = COLUMNS
    return w


def _ask(get, params, wait, tries=5):
    """One EIA request. Slow or broken replies are retried; a refusal is not."""
    import requests

    for n in range(1, tries + 1):
        try:
            reply = get(EIA_URL, params=params, timeout=60)
            if reply.status_code == 200:
                return reply
            problem = f"EIA answered with status {reply.status_code}"
            if reply.status_code != 429 and reply.status_code < 500:
                break
        except requests.RequestException as err:  # never show its text: it can contain the key
            problem = f"EIA could not be reached ({type(err).__name__})"
        if n < tries:
            print(f"{problem}, trying again")
            wait(30 * n)
    raise RuntimeError(problem)


def from_eia(start, end, key=None, get=None, wait=time.sleep) -> pd.DataFrame:
    """Recent hours straight from EIA. `start` and `end` are UTC."""
    import requests

    key = key or os.environ.get("EIA_API_KEY")
    if not key:
        raise RuntimeError(
            "Set EIA_API_KEY first. It is free: https://www.eia.gov/opendata/register.php"
        )
    get = get or requests.get
    rows, offset = [], 0
    while True:
        params = [
            ("api_key", key), ("frequency", "hourly"), ("data[0]", "value"),
            ("start", pd.Timestamp(start).strftime("%Y-%m-%dT%H")),
            ("end", pd.Timestamp(end).strftime("%Y-%m-%dT%H")),
            ("facets[type][]", "D"), ("facets[type][]", "DF"),
            *[("facets[respondent][]", g) for g in GRIDS],
            ("sort[0][column]", "period"), ("sort[0][direction]", "asc"),
            ("sort[1][column]", "respondent"), ("sort[1][direction]", "asc"),
            ("sort[2][column]", "type"), ("sort[2][direction]", "asc"),
            ("offset", offset), ("length", 5000),
        ]
        page = _ask(get, params, wait).json()["response"]["data"]
        rows += page
        if len(page) < 5000:
            return parse_eia(rows)
        offset += 5000


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Newer values win, but a blank never overwrites a number."""
    keys = ["grid", "hour_utc"]
    out = new.set_index(keys).combine_first(old.set_index(keys)).reset_index()
    return out[COLUMNS].sort_values(keys).reset_index(drop=True)


def load(path: Path) -> dict[str, pd.DataFrame]:
    """One tidy hourly table per grid, with the operator's forecast on the right hour."""
    d = pd.read_parquet(path)
    out = {}
    for code, g in d.groupby("grid"):
        g = g.set_index("hour_utc").sort_index()
        hours = pd.date_range(g.index[0], g.index[-1], freq="h", name="hour_utc")
        g = g.reindex(hours)
        shift = GRIDS[code].operator_shift_hours
        out[code] = pd.DataFrame(
            {
                "demand": clean(g.demand),
                "operator_raw": clean(g.operator_raw),
                "operator": clean(g.operator_raw).shift(shift),
            }
        )
    return out


def local_day(hours_utc: pd.DatetimeIndex, tz: str) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Local calendar day and starting hour (0 to 23) for hour-ending UTC stamps."""
    begins = (hours_utc - pd.Timedelta(hours=1)).tz_localize("UTC").tz_convert(tz)
    return begins.normalize().tz_localize(None), begins.hour.values
