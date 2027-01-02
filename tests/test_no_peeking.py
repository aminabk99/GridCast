"""The most important tests here: a forecast must not see anything from after its deadline."""

import numpy as np
import pandas as pd
import pytest

from gridcast import features, score
from gridcast.grids import GRIDS


@pytest.fixture
def world():
    rng = np.random.default_rng(0)
    hours = pd.date_range("2025-01-01", "2025-07-20", freq="h")
    demand = pd.Series(50_000 + 8_000 * np.sin(hours.hour / 24 * 6.28) + rng.normal(0, 500, len(hours)), hours)
    rows = []
    for d in pd.date_range("2025-01-01", "2025-07-18"):
        valid = pd.date_range(d + pd.Timedelta(hours=7), periods=54, freq="h")
        rows.append(pd.DataFrame({"issue_date": d, "valid_utc": valid, "temp": rng.normal(20, 5, 54),
                                  "rh": 50.0, "solar": 100.0}))
    return demand, pd.concat(rows)


@pytest.mark.parametrize("code", GRIDS)
@pytest.mark.parametrize("day", ["2025-02-10", "2025-03-09", "2025-07-15"])
def test_later_data_changes_nothing(world, code, day):
    demand, weather = world
    day = pd.Timestamp(day)
    before = features.build(demand, weather, GRIDS[code].tz, [day])
    cutoff = day - pd.Timedelta(hours=12)  # 12:00 UTC the day before
    demand2, weather2 = demand.copy(), weather.copy()
    demand2[demand2.index > cutoff] *= 3
    weather2.loc[weather2.issue_date > day - pd.Timedelta(days=1), "temp"] += 40
    after = features.build(demand2, weather2, GRIDS[code].tz, [day])
    pd.testing.assert_frame_equal(before, after)


def test_the_scramble_would_be_noticed(world):
    """Guards the test above: changing data just inside the deadline must show up."""
    demand, weather = world
    day = pd.Timestamp("2025-07-15")
    before = features.build(demand, weather, "America/New_York", [day])
    demand2 = demand.copy()
    demand2[day - pd.Timedelta(hours=12)] *= 3
    after = features.build(demand2, weather, "America/New_York", [day])
    assert not before.last_24h.equals(after.last_24h)


def test_bias_correction_uses_only_the_past(world):
    demand, _ = world
    operator, day = demand * 1.05, pd.Timestamp("2025-07-14")
    changed = demand.copy()
    changed[changed.index > day + pd.Timedelta(hours=12)] *= 2
    a = score.bias_correction(operator, demand, [day])
    b = score.bias_correction(operator, changed, [day])
    assert a == b == pytest.approx(1 / 1.05)


@pytest.mark.parametrize("day,n", [("2025-03-09", 23), ("2025-07-15", 24)])
def test_clock_change_days(world, day, n):
    demand, weather = world
    assert len(features.build(demand, weather, "America/New_York", [day])) == n
    assert len(features.build(demand, weather, GRIDS["MISO"].tz, [day])) == 24


def test_sunlight_is_turned_back_into_hourly_values():
    from gridcast.weather import hourly_solar
    true = np.array([[0.0], [0], [60], [120], [300], [420], [500], [600]])
    valid = pd.date_range("2025-06-01T07:00", periods=8, freq="h")
    running = np.vstack([np.cumsum(true[:6], 0) / np.arange(1, 7)[:, None], [[500.0]], [[550.0]]])
    assert hourly_solar(running, valid) == pytest.approx(true)


def test_regression_ignores_unfinished_days(world):
    """Changing demand on the issue day or later must not move that day's regression."""
    from gridcast.model import REGRESSION_START, add_regression
    demand, weather = world
    shift = pd.Timestamp("2022-06-01") - pd.Timestamp("2025-01-01")
    demand.index = demand.index + shift
    weather = weather.assign(issue_date=weather.issue_date + shift, valid_utc=weather.valid_utc + shift)
    days = pd.date_range("2022-06-20", "2022-12-10")
    t = features.build(demand, weather, "America/New_York", days)
    t["demand"] = demand.reindex(t.hour_utc).values
    target = REGRESSION_START + pd.Timedelta(days=7 * 24)
    before = add_regression(t)
    changed = t.assign(demand=t.demand.where(t.day < target - pd.Timedelta(days=1), 1.0))
    after = add_regression(changed)
    at = t.day == target
    assert before.regression[at].notna().all()
    pd.testing.assert_series_equal(before.regression[at], after.regression[at])


def test_recent_misses_stop_at_the_deadline(world):
    """Version 2's inputs: demand after 12:00 UTC on the issue day must not reach them."""
    from gridcast.model import add_recent_misses
    demand, weather = world
    target = pd.Timestamp("2025-07-15")
    cutoff = target - pd.Timedelta(hours=12)
    t = features.build(demand, weather, "America/New_York", pd.date_range("2025-06-01", "2025-07-16"))
    t["regression"] = 0.01
    def inputs(d):
        out = add_recent_misses(t.assign(demand=d.reindex(t.hour_utc).values))
        return out.loc[out.day == target, [c for c in out if c.startswith("miss_")]]
    before = inputs(demand)
    later, earlier = demand.copy(), demand.copy()
    later[later.index > cutoff] *= 3
    earlier[cutoff] *= 3
    pd.testing.assert_frame_equal(before, inputs(later))
    assert before.notna().all()[["miss_24h", "miss_72h", "miss_168h"]].all()
    assert not before.equals(inputs(earlier))
