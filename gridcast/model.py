"""The forecaster: two kinds of model that fail in different ways, averaged.

1. A regression for each hour of the day, refitted weekly. It handles record heat, because
   it can follow a trend beyond anything it has seen.
2. Gradient-boosted trees, which find patterns nobody wrote down but cannot go past
   the range of their training data. One set of trees works alone; the other also sees what
   the regression predicted. The final forecast averages the two sets.

Both predict demand relative to the last four weeks' average, so growth (for example
from new data centers) moves the baseline instead of confusing the models.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import LAST_DEMAND_HOUR_UTC, columns

PARAMS = dict(
    learning_rate=0.06, num_leaves=31, min_data_in_leaf=60, feature_fraction=0.6,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbosity=-1,
    deterministic=True, force_row_wise=True,
)
ROUNDS = 400
HALF_LIFE_DAYS = 730  # older years count for less
REGRESSION_START = pd.Timestamp("2022-06-15")


def _regression_inputs(t: pd.DataFrame) -> pd.DataFrame:
    x = {"one": 1.0}
    for name, series in [("now", t.temp), ("6h", t.temp_mean_6h), ("24h", t.temp_mean_24h)]:
        x[name] = series / 10
        for knot in (5, 12, 18, 22, 26):  # lets the slope change as heating and cooling start
            x[f"{name}_above_{knot}"] = (series - knot).clip(lower=0) / 10
    x["muggy"] = (t.dew_point - 14).clip(lower=0) / 10
    x["muggy_heat"] = x["muggy"] * x["6h_above_18"]
    x["solar"], x["solar_day"] = t.solar / 500, t.solar_day / 200
    for d in range(9):
        x[f"day_type_{d}"] = (t.day_type == d).astype(float)
    x["after_holiday"], x["before_holiday"] = t.yesterday_holiday, t.tomorrow_holiday
    x["sin"], x["cos"] = t.season_sin, t.season_cos
    x["sin_cos"], x["cos_2"] = t.season_sin * t.season_cos, t.season_cos**2
    for c in ("demand_2d", "demand_3d", "demand_7d", "demand_14d", "last_24h", "same_24h_last_week"):
        x[c] = np.log(t[c])
    x["last_6h"] = t.last_6h_vs_day_before - 1
    for lag in (2, 7):
        x[f"temp_change_{lag}"] = t[f"temp_change_{lag}d"] / 10
        x[f"solar_change_{lag}"] = t[f"solar_change_{lag}d"] / 500
    return pd.DataFrame(x, index=t.index)


def add_regression(t: pd.DataFrame, half_life=365, window=1200, penalty=0.3) -> pd.DataFrame:
    """Add each day's regression forecast, fitted only on days finished before it was issued."""
    x = _regression_inputs(t)
    y = np.log(t.demand / t.level).values
    usable = x.notna().all(axis=1).values
    x, out = x.fillna(0).values, np.full(len(t), np.nan)
    day = (t.day - REGRESSION_START).dt.days.values
    ridge = np.eye(x.shape[1]) * penalty
    ridge[0, 0] = 1e-6
    for hour in range(24):
        rows = np.where(t.hour.values == hour)[0]
        d, good = day[rows], usable[rows] & np.isfinite(y[rows])
        for week in range(0, d.max() + 1, 7):
            fit = rows[good & (d < week - 1) & (d >= week - window)]
            use = rows[(d >= week) & (d < week + 7) & usable[rows]]
            if len(use) and len(fit) > 100:
                w = 0.5 ** ((week - day[fit]) / half_life)
                xw = x[fit] * w[:, None]
                out[use] = x[use] @ np.linalg.solve(xw.T @ x[fit] + ridge, xw.T @ y[fit])
    return t.assign(regression=out)


def add_recent_misses(t: pd.DataFrame) -> pd.DataFrame:
    """Add how wrong the regression has been lately, using only hours before the deadline.

    If it has been 3% low all week, the trees can learn to trust it less, or lift the forecast.
    The regression's past forecasts were fitted on earlier weeks, so these are honest misses.
    """
    miss = pd.Series((np.log(t.demand / t.level) - t.regression).values, pd.DatetimeIndex(t.hour_utc))
    cutoff = t.issue_date + pd.Timedelta(hours=LAST_DEMAND_HOUR_UTC)
    t = t.copy()
    for hours in (24, 72, 168):
        t[f"miss_{hours}h"] = miss.rolling(hours, min_periods=hours // 2).mean().reindex(pd.DatetimeIndex(cutoff)).values
    two_days_ago = t.hour_utc - pd.Timedelta(days=2)
    t["miss_same_hour"] = np.where(two_days_ago <= cutoff, miss.reindex(pd.DatetimeIndex(two_days_ago)).values, np.nan)
    return t


# What may differ between versions. These defaults are version 1, and must never change:
# a new idea is a new entry in models/registry.json.
RECIPE = {"seeds": [1, 2], "recent_misses": False, "share_with_regression": 0.5}


def prepare(table: pd.DataFrame, recipe: dict) -> pd.DataFrame:
    """Add the extra inputs a version asks for. Needs the whole table, not only the day ahead."""
    return add_recent_misses(table) if {**RECIPE, **recipe}["recent_misses"] else table


class Forecaster:
    def __init__(self, recipe=None, threads=0):
        unknown = set(recipe or {}) - set(RECIPE)
        if unknown:
            raise ValueError(f"Unknown settings in the recipe: {sorted(unknown)}")
        self.recipe, self.threads = {**RECIPE, **(recipe or {})}, threads

    def _trees(self, t, features, objective):
        age = (t.day.max() - t.day).dt.days
        data = lgb.Dataset(
            t[features], np.log(t.demand / t.level), weight=0.5 ** (age / HALF_LIFE_DAYS),
            categorical_feature=["day_type"], free_raw_data=False,
        )
        params = {**PARAMS, "objective": objective, "num_threads": self.threads}
        return [lgb.train({**params, "seed": s}, data, ROUNDS) for s in self.recipe["seeds"]]

    def fit(self, table: pd.DataFrame):
        t = table.dropna(subset=["demand", "level", "temp"])
        both = columns(t)
        alone = [c for c in both if c != "regression"]
        self.parts = [
            (alone, self._trees(t, alone, "l2")),
            (both, self._trees(t[t.day >= REGRESSION_START], both, "l1")),
        ]
        return self

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        logs = [np.mean([m.predict(table[f]) for m in models], axis=0) for f, models in self.parts]
        w = self.recipe["share_with_regression"]
        return np.exp((1 - w) * logs[0] + w * logs[1]) * table.level.values
