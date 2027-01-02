"""Which model makes the real forecast, which one is on trial, and when they may swap.

`models/registry.json` holds every version, its settings, and a dated history of changes.
Each version also has `models/<name>/card.json`, with its scores on past days.

Two slots exist. `live` makes the public forecast. `beside` forecasts the same days from the
same data, in `trials/`, and is scored the same way, but never replaces the real forecast.

    python -m gridcast.versions status
    python -m gridcast.versions promote     # refused unless the trial was won
    python -m gridcast.versions rollback    # back to the previous live version, always allowed
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# The trial's rules, fixed before the first trial began. Looking every day and stopping at the
# first good moment would let a lucky model through, so there are only three looks.
LOOKS = (28, 56, 84)  # scored days
CONFIDENCE = 0.98  # at each look. Over all three, an equally good model gets through about 5% of the time
WORST_GRID = 1.10  # no single grid may get more than 10% worse
WATCH_DAYS, WATCH_RATIO = 14, 1.05  # after a swap: is the new one 5% worse than the old one?


def load() -> dict:
    return json.loads((MODELS / "registry.json").read_text())


def save(registry: dict):
    (MODELS / "registry.json").write_text(json.dumps(registry, indent=1) + "\n")


def card(name: str) -> dict:
    return json.loads((MODELS / name / "card.json").read_text())


def ranges(name: str) -> pd.DataFrame:
    return pd.read_csv(MODELS / name / "ranges.csv")


def paired(daily: pd.DataFrame, new: str, old: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily errors of both versions, on days when both were scored on every grid."""
    t = daily.pivot_table(index="day", columns=["version", "grid"], values="ours")
    if new not in t or old not in t:
        return pd.DataFrame(), pd.DataFrame()
    t = t.dropna()
    return t[new], t[old]


def judge(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Has the version on trial earned the live slot? One row per day, one column per grid.

    Days are averaged into weeks first, because neighbouring days share weather and are not
    separate evidence. The new version must be better with 98% confidence, at one of three
    fixed looks, without getting much worse on any grid.
    """
    days = len(new)
    out = {"days": days, "looks": list(LOOKS), "verdict": "collecting",
           "next_look": next((n for n in LOOKS if n > days), None)}
    if days:
        out |= {"new": round(float(new.values.mean()), 2), "old": round(float(old.values.mean()), 2)}
    for look in (n for n in LOOKS if n <= days):
        a, b = new.iloc[:look], old.iloc[:look]
        gain = (b.mean(axis=1) - a.mean(axis=1)).values.reshape(-1, 7).mean(axis=1)
        sure = gain.mean() - stats.t.ppf(CONFIDENCE, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
        worst = float((a.mean() / b.mean()).max())
        out |= {"looked_at": look, "gain": round(float(gain.mean()), 3),
                "gain_at_least": round(float(sure), 3), "worst_grid_ratio": round(worst, 3)}
        if sure > 0 and worst <= WORST_GRID:
            return out | {"verdict": "passed", "next_look": None}
    if days >= LOOKS[-1]:
        out["verdict"] = "failed"
    return out


def watch(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """After a swap the old version keeps forecasting, in case the new one disappoints."""
    a, b = new.tail(WATCH_DAYS), old.tail(WATCH_DAYS)
    out = {"days": len(new), "verdict": "collecting"}
    if len(new):
        out |= {"new": round(float(a.values.mean()), 2), "old": round(float(b.values.mean()), 2)}
    if len(a) == WATCH_DAYS:
        out["verdict"] = "roll back" if out["new"] > WATCH_RATIO * out["old"] else "fine"
    return out


def trial(registry: dict, daily: pd.DataFrame) -> dict | None:
    """Where the comparison between the two slots stands."""
    live, beside = registry["live"], registry["beside"]
    if not beside:
        return None
    began = registry["beside_since"]
    d = daily[daily.day >= began]
    if registry["beside_role"] == "trial":
        return {"role": "trial", "version": beside, "against": live, "since": began,
                **judge(*paired(d, beside, live))}
    return {"role": "watch", "version": live, "against": beside, "since": began,
            **watch(*paired(d, live, beside))}


def change(registry: dict, action: str, today: str, result: dict | None) -> dict:
    """Swap the slots, or refuse. The version that leaves the live slot keeps running beside."""
    r = json.loads(json.dumps(registry))
    live, beside = r["live"], r["beside"]
    if action == "promote":
        if r["beside_role"] != "trial" or not beside:
            raise ValueError("No version is on trial.")
        if not result or result["version"] != beside or result["verdict"] != "passed":
            raise ValueError(f"{beside} has not won its trial (now: {result and result['verdict']}).")
        note = (f"Won its trial against {live} after {result['looked_at']} scored days, "
                f"with an average miss {result['gain']:.2f} points lower.")
    elif action == "rollback":
        if r["beside_role"] != "watch" or not beside:
            raise ValueError("There is no earlier live version running to go back to.")
        note = f"Brought back in place of {live}."
    else:
        raise ValueError(f"Unknown action {action!r}")
    r |= {"live": beside, "beside": live, "beside_since": today,
          "beside_role": "watch" if action == "promote" else "retired"}
    if action == "rollback":  # the version that disappointed does not get an automatic second go
        r["beside"] = None
    r["history"].append({"day": today, "version": beside, "event": action, "note": note})
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("action", choices=["status", "promote", "rollback"])
    a = p.parse_args()
    site = json.loads((ROOT / "docs" / "data.json").read_text())
    registry, result = load(), site["models"]["trial"]
    print(f"live: {registry['live']}, beside: {registry['beside']} ({registry['beside_role']})")
    print(json.dumps(result, indent=1))
    if a.action == "status":
        return
    today = f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}"
    try:
        save(change(registry, a.action, today, result))
    except ValueError as no:
        raise SystemExit(f"Refused: {no}")
    print(f"{a.action} done: {load()['live']} makes the next forecast.")


if __name__ == "__main__":
    main()
