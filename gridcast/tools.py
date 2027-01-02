"""Questions an AI assistant can ask. Every number it gives comes from these functions.

They only read saved results, so an answer can be checked against the same files.
"""

import json
from pathlib import Path

import pandas as pd

from .backtest import RESULTS, ROOT
from .demand import local_day
from .grids import GRIDS

NAMES = {n.lower(): g.code for g in GRIDS.values() for n in (g.code, g.name)}


def _grid(name: str) -> str:
    code = NAMES.get(name.strip().lower())
    if not code:
        raise ValueError(f"Unknown grid {name!r}. Choose from: {', '.join(g.name for g in GRIDS.values())}")
    return code


def _forecast_file(day: str) -> dict:
    files = {p.stem: p for p in sorted((ROOT / "forecasts").glob("*.json"))}
    if not files:
        raise ValueError("No live forecasts have been issued yet. Backtest questions still work.")
    if day == "latest":
        day = max(files)
    if day not in files:
        raise ValueError(f"No live forecast for {day}. Available: {min(files)} to {max(files)}.")
    return json.loads(files[day].read_text())


def list_grids() -> list[dict]:
    """The power grids covered, with the area each one serves."""
    return [{"code": g.code, "name": g.name, "region": g.region} for g in GRIDS.values()]


def get_forecast(grid: str, day: str = "latest") -> dict:
    """The live demand forecast for one grid and day (YYYY-MM-DD, or "latest"): the peak, the
    low point, the daily total and every hour, in megawatts, with the likely (80%) range."""
    code, f = _grid(grid), _forecast_file(day)
    g = f["grids"][code]
    hours = [
        {"local_hour": h, "forecast_mw": v, "likely_low_mw": lo, "likely_high_mw": hi, "temp_c": t}
        for h, v, lo, hi, t in zip(g["local_hour"], g["forecast"], g["low"], g["high"], g["temp_c"])
    ]
    return {
        "grid": GRIDS[code].name, "day": f["day"], "issued_at": f["issued_at"],
        "peak": max(hours, key=lambda x: x["forecast_mw"]),
        "lowest": min(hours, key=lambda x: x["forecast_mw"]),
        "total_mwh": sum(g["forecast"]), "hours": hours,
    }


def get_live_record(grid: str) -> dict:
    """How the live forecasts have scored so far against the grid operator's own forecast.
    Errors are average percent misses, so lower is better."""
    code = _grid(grid)
    site = json.loads((ROOT / "docs" / "data.json").read_text())
    days = site["grids"][code]["live"]
    if not days:
        return {"grid": GRIDS[code].name, "days_scored": 0, "note": "No live day has been scored yet."}
    d = pd.DataFrame(days)
    return {
        "grid": GRIDS[code].name, "days_scored": len(d), "from": d.day.min(), "to": d.day.max(),
        "our_error_pct": round(d.ours.mean(), 2),
        "combined_error_pct": round(d.combined.mean(), 2),
        "operator_error_pct_as_published": round(d.operator_raw.mean(), 2),
        "operator_error_pct_corrected": round(d.operator_fair.mean(), 2),
        "days_we_beat_corrected_operator": int((d.ours < d.operator_fair).sum()),
        "worst_day": d.loc[d.ours.idxmax(), ["day", "ours"]].to_dict(),
    }


def get_backtest(grid: str) -> dict:
    """Results from the year-long replay on past data: our model, the operator's forecast (as
    published, and corrected for timing and steady bias), a blend of ours and the operator's, and
    the textbook methods. This is a
    test on history, not a live record. Errors are average percent misses, lower is better."""
    code = _grid(grid)
    b = json.loads((RESULTS / "backtest.json").read_text())
    r = b["grids"][code]
    return {
        "grid": GRIDS[code].name, "period": b["test_year"], "days": r["days"],
        "our_error_pct": r["ours"],
        "combined_error_pct": r["combined"],
        "our_share_of_combined": b["our_share_of_combined"][code],
        "operator_error_pct_as_published": r["operator_raw"],
        "operator_error_pct_corrected": r["operator_fair"],
        "days_we_beat_corrected_operator": r["days_won_vs_fair"],
        "days_combined_beat_corrected_operator": r["days_combined_won_vs_fair"],
        "error_at_daily_peak_pct": {"ours": r["peak_hour_error_ours"],
                                    "operator_corrected": r["peak_hour_error_operator_fair"]},
        "textbook_methods_error_pct": b.get("classics", {}).get(code, {}),
    }


def get_past_day(grid: str, day: str) -> dict:
    """What happened on one day (YYYY-MM-DD) of the year-long replay: real demand, our forecast
    and the operator's corrected forecast, hour by hour, in megawatts."""
    code = _grid(grid)
    t = pd.read_parquet(RESULTS / "backtest_hourly.parquet")
    d = t[(t.grid == code) & (t.day == pd.Timestamp(day))]
    if d.empty:
        raise ValueError(f"The replay covers {t.day.min():%Y-%m-%d} to {t.day.max():%Y-%m-%d}.")
    err = lambda c: round(float(((d[c] - d.demand).abs() / d.demand).mean() * 100), 2)
    _, hour = local_day(pd.DatetimeIndex(d.hour_utc), GRIDS[code].tz)
    num = lambda v: None if pd.isna(v) else int(round(v))
    return {
        "grid": GRIDS[code].name, "day": day,
        "our_error_pct": err("ours"), "operator_error_pct_corrected": err("operator_fair"),
        "hours": [{"local_hour": int(h), "actual_mw": num(a), "our_forecast_mw": num(o), "operator_mw": num(p)}
                  for h, a, o, p in zip(hour, d.demand, d.ours, d.operator_fair)],
    }


def _site(part: str) -> dict:
    found = json.loads((ROOT / "docs" / "data.json").read_text()).get(part)
    if not found:
        raise ValueError("The daily run has not saved this yet.")
    return found


def get_model_versions() -> dict:
    """Every version of the model, which one is live, which is on trial and how the trial stands,
    and the dated history of changes. Scores are average percent misses on past days."""
    return _site("models")


def get_health(grid: str) -> dict:
    """The health checks for one grid: recent error, steady lean, how often real demand stayed in
    the likely range, and whether inputs are unusual. Also every alert open on any grid."""
    code, h = _grid(grid), _site("health")
    return {"grid": GRIDS[code].name, **h["grids"][code], "open_alerts_all_grids": h["alerts"]}


TOOLS = [list_grids, get_forecast, get_live_record, get_backtest, get_past_day,
         get_model_versions, get_health]
