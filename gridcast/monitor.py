"""Health checks on the live forecast, and the alerts they raise.

Four checks compare recent forecasts with what was normal for the same model in its check year:

    error   average miss over the last 7 scored days
    behind  the same, minus the grid operator's miss, so that hard weeks count for less
    lean    how far forecasts sit above or below real demand over the last 7 scored days
    range   how often real demand landed inside the likely range over the last 14 scored days

A fifth, `timing`, asks whether the last 7 days would fit better one hour earlier or later. That
catches clock mistakes, which are common around data stamped by hour and barely raise the error.

One more looks at the inputs, before any forecast can be scored: does the last fortnight of
weather and demand look like the same season in earlier years? Unusual inputs are shown as a
warning only, because a cold snap is unusual but not a fault.

    python -m gridcast.monitor    # open and close GitHub issues to match the alerts

The limits come from calibrate.py, which also tests how well these alarms work.
"""

import json
import subprocess

import numpy as np
import pandas as pd

from . import versions
from .grids import GRIDS

ROOT, RESULTS = versions.ROOT, versions.ROOT / "results"
WINDOW = {"error": 7, "behind": 7, "lean": 7, "timing": 7, "range": 14}
LABEL = "gridcast-alert"
INPUTS = {"temp": "temperature", "dew_point": "humidity", "solar": "sunlight", "demand_2d": "daily shape of demand"}
RECENT_DAYS, SEASON_DAYS = 14, 21


# ---- Checks on scored forecasts

def measure(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per grid and day from hourly rows, with everything the checks need."""
    r = rows.dropna(subset=["demand", "ours", "operator_fair"]).sort_values(["grid", "hour_utc"])
    off = (r.ours - r.demand) / r.demand * 100
    day = [r.grid, r.day]
    near = r.groupby(["grid", "day"]).ours
    earlier, later = near.shift(-1), near.shift(1)
    inner = earlier.notna() & later.notna()  # hours where all three alignments can be compared
    miss = lambda forecast: ((forecast - r.demand).abs() / r.demand * 100).where(inner)
    return pd.DataFrame({
        "ours": off.abs(), "lean": off, "operator_fair": (r.operator_fair - r.demand).abs() / r.demand * 100,
        "inside": ((r.demand >= r.low) & (r.demand <= r.high)) * 100.0,
        "on_time": miss(r.ours), "if_earlier": miss(earlier), "if_later": miss(later),
    }).groupby(day).mean().reset_index()


def signals(days: pd.DataFrame) -> pd.DataFrame:
    """The checks for one grid, one row per scored day. Takes rows from `measure`."""
    d = days.sort_values("day")
    recent = lambda values, check: values.rolling(WINDOW[check]).mean()
    moved = np.minimum(recent(d.if_earlier, "timing"), recent(d.if_later, "timing"))
    return pd.DataFrame({
        "error": recent(d.ours, "error"), "behind": recent(d.ours - d.operator_fair, "behind"),
        "lean": recent(d.lean, "lean").abs(), "timing": recent(d.on_time, "timing") / moved,
        "range": recent(d.inside, "range"),
    }).set_index(d.day)


def limits(days: pd.DataFrame) -> dict:
    """What counts as unusual: beyond all but 1% of the same model's windows in the check year."""
    s = signals(days)
    top = {c: round(float(s[c].quantile(0.99)), 2) for c in ("error", "behind", "lean")}
    # Above 1, the forecast fits better an hour away from where it is. A little above is luck: with a
    # limit of 1, this raised 11 false alarms on the test year, so it must fit 10% better.
    return {**top, "timing": 1.1, "range": round(float(s.range.quantile(0.01)), 1)}


def state(check: str, value, limit: float) -> str:
    """ok, near or high. `near` keeps an open alert open, so it does not flicker at the limit."""
    if value is None or pd.isna(value):
        return "collecting"
    if check == "range":
        return "high" if value < limit else "near" if value < limit + 3 else "ok"
    if check in ("behind", "timing"):  # "behind" can be negative, and timing is normally just under 1
        return "high" if value > limit else "near" if value > limit - 0.1 else "ok"
    return "high" if value > limit else "near" if value > 0.9 * limit else "ok"


def check_grid(days: pd.DataFrame, limit: dict) -> dict:
    s, out = signals(days), {}
    for check in WINDOW:
        value = None if s.empty or pd.isna(s[check].iloc[-1]) else round(float(s[check].iloc[-1]), 2)
        out[check] = {"value": value, "limit": limit[check], "state": state(check, value, limit[check])}
    return out


def missing_days(issued: list[str], now: pd.Timestamp, since: str) -> list[str]:
    """Days in the last week that started without a forecast. They are never filled in later."""
    first = max(pd.Timestamp(since), now.normalize() - pd.Timedelta(days=7))
    due = pd.date_range(first, (now - pd.Timedelta(hours=4)).normalize())
    return [f"{d:%Y-%m-%d}" for d in due if f"{d:%Y-%m-%d}" not in issued]


def report(daily: pd.DataFrame, registry: dict, inputs: dict, issued: list[str], now) -> dict:
    """Everything the health section shows, and the alerts that should be open."""
    live = registry["live"]
    limit = versions.card(live)["limits"]
    grids, alerts, near = {}, [], []
    for code, g in GRIDS.items():
        d = daily[(daily.grid == code) & (daily.version == live)]
        checks = check_grid(d, limit[code])
        grids[code] = {"scored_days": len(d), "checks": checks, "inputs": inputs.get(code)}
        for check, c in checks.items():
            key = f"{check}-{code}"
            if c["state"] == "near":
                near.append(key)
            if c["state"] == "high":
                alerts.append({"key": key, "title": f"{g.name}: {TITLES[check]}", "text": explain(check, c, d, live)})
    gone = missing_days(issued, now, registry["checked_since"])
    if gone:
        alerts.append({"key": "missing", "title": "A day has no forecast",
                       "text": f"No forecast was made in time for: {', '.join(gone)}. It cannot be added "
                               "later. Check the Daily forecast runs under Actions."})
    result = versions.trial(registry, daily)
    if result and result["verdict"] in ("passed", "failed", "roll back"):
        alerts.append({"key": f"trial-{result['version']}-{result['verdict'].replace(' ', '-')}", **decision(result)})
    return {"grids": grids, "alerts": alerts, "near": near, "missing": gone, "trial": result}


TITLES = {"error": "forecast errors have risen", "behind": "falling behind the grid operator",
          "lean": "forecasts lean one way", "timing": "forecasts look one hour off",
          "range": "real demand keeps leaving the likely range"}


def explain(check: str, c: dict, days: pd.DataFrame, version: str) -> str:
    d = days.sort_values("day").tail(WINDOW[check])
    if check == "error":
        operator = d.operator_fair.mean()
        return (f"Over the last {len(d)} scored days, {version} missed by {c['value']}% on average. The limit "
                f"is {c['limit']}%. The grid operator, corrected, missed by {operator:.2f}% on the same days. "
                "If both are high, the days were hard. If only ours is, look at the model or its inputs.")
    if check == "behind":
        return (f"Over the last {len(d)} scored days, {version}'s average miss was {c['value']} points higher than the "
                f"corrected grid operator's. The limit is {c['limit']}. The operator had the same weather, so this "
                "points at the model or its inputs.")
    if check == "timing":
        way = "earlier" if d.if_earlier.mean() < d.if_later.mean() else "later"
        return (f"Over the last {len(d)} scored days, {version} would fit real demand better if moved one hour {way}. "
                "Check for a clock change, or for hours stamped differently in the source data.")
    if check == "lean":
        side = "above" if d.lean.mean() > 0 else "below"
        return (f"Over the last {len(d)} scored days, {version} sat {c['value']}% {side} real demand on average. "
                f"The limit is {c['limit']}%. A steady lean can mean demand has changed level.")
    return (f"Over the last {len(d)} scored days, real demand was inside {version}'s likely range "
            f"{c['value']}% of the time. It should be about 80%, and the limit is {c['limit']}%.")


def decision(r: dict) -> dict:
    v, old = r["version"], r["against"]
    if r["verdict"] == "passed":
        return {"title": f"{v} won its trial against {old}",
                "text": f"After {r['looked_at']} scored days, {v}'s average miss was {r['gain']:.2f} points lower "
                        f"than {old}'s (98% sure of at least {r['gain_at_least']:.2f}).\n\nTo switch, open Actions, "
                        "**Change the live model**, and run `promote`. The old version keeps running beside it."}
    if r["verdict"] == "failed":
        return {"title": f"{v} did not beat {old}",
                "text": f"After {r['looked_at']} scored days, {v} has not shown it is better, so {old} stays live."}
    return {"title": f"{v} is doing worse than {old}, the version it replaced",
            "text": f"Over the last {versions.WATCH_DAYS} scored days {v} missed by {r['new']}% and {old} by "
                    f"{r['old']}%.\n\nTo go back, open Actions, **Change the live model**, and run `rollback`."}


# ---- Checks on inputs

def shift(now: pd.Series, usual: pd.Series, bins=10) -> float:
    """Population stability index: 0 when two samples are spread alike, larger when they differ."""
    now, usual = now.dropna(), usual.dropna()
    edges = np.unique(usual.quantile(np.linspace(0, 1, bins + 1)).values)[1:-1]
    share = lambda s: np.maximum(np.bincount(np.searchsorted(edges, s.values), minlength=len(edges) + 1) / len(s), 1e-3)
    a, b = share(now), share(usual)
    return float(((a - b) * np.log(a / b)).sum())


def input_shift(table: pd.DataFrame, day: pd.Timestamp) -> dict:
    """The last fortnight of each input, against the same time of year in earlier years."""
    recent = table[(table.day > day - pd.Timedelta(days=RECENT_DAYS)) & (table.day <= day)]
    back = (day - table.day).dt.days
    off = (back + SEASON_DAYS) % 365.25 - SEASON_DAYS
    usual = table[(back > 180) & (off.abs() <= SEASON_DAYS)]
    return {name: round(shift(recent[name], usual[name]), 2) for name in INPUTS}


def input_states(shifts: dict, limit: dict) -> dict:
    return {k: {"value": v, "limit": limit[k], "state": "unusual" if v > limit[k] else "ok"} for k, v in shifts.items()}


# ---- GitHub issues

def _gh(*args) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def sync_issues(health: dict, gh=_gh):
    """One issue per alert: opened when it starts, closed when it is over."""
    gh("label", "create", LABEL, "--force", "--color", "D93F0B", "--description", "Opened by Gridcast's health checks")
    found = json.loads(gh("issue", "list", "--label", LABEL, "--state", "open", "--limit", "100", "--json", "number,body"))
    mark = lambda key: f"<!-- gridcast:{key} -->"
    wanted = {a["key"]: a for a in health["alerts"]}
    for key, a in wanted.items():
        if not any(mark(key) in i["body"] for i in found):
            gh("issue", "create", "--title", a["title"], "--label", LABEL, "--body", f"{a['text']}\n\n{mark(key)}")
            print("opened:", a["title"])
    keep = [mark(k) for k in [*wanted, *health["near"]]]
    for i in found:
        if not any(m in i["body"] for m in keep):
            gh("issue", "close", str(i["number"]), "--comment", "This is back within its normal limits, or has been dealt with.")
            print("closed:", i["number"])


if __name__ == "__main__":
    sync_issues(json.loads((ROOT / "docs" / "data.json").read_text())["health"])
