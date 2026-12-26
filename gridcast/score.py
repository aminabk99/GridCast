"""Scoring rules shared by the backtest and the live scoreboard."""

import numpy as np
import pandas as pd

BIAS_WINDOW_DAYS = 28


def mape(forecast, actual) -> float:
    """Average miss, as a percentage of real demand."""
    return float(np.nanmean(np.abs(forecast - actual) / actual) * 100)


def bias_correction(operator: pd.Series, actual: pd.Series, issue_dates) -> np.ndarray:
    """Multiplier that removes an operator's own recent average lean.

    Some operators forecast a slightly different quantity from the one EIA publishes,
    so they sit a steady few percent high or low. Beating that offset is not skill.
    Uses only hours known at 12:00 UTC on each issue date, the same cutoff as our model.
    """
    ratio = (actual / operator).rolling(BIAS_WINDOW_DAYS * 24, min_periods=7 * 24).median()
    noon = pd.DatetimeIndex(issue_dates) + pd.Timedelta(hours=12)
    return ratio.reindex(noon).values


def beats(ours: pd.Series, theirs: pd.Series, seed=0, draws=2000) -> tuple[float, float]:
    """95% range for (their daily error minus ours), resampling whole weeks."""
    gap = (theirs - ours).dropna()
    weeks = [g.values for _, g in gap.groupby(gap.index.to_period("W"))]
    rng = np.random.default_rng(seed)
    means = [
        np.concatenate([weeks[i] for i in rng.integers(0, len(weeks), len(weeks))]).mean()
        for _ in range(draws)
    ]
    return tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))
