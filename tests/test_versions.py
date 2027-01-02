"""The rules that decide which model is live, and proof that old versions have not changed."""

import json

import numpy as np
import pandas as pd
import pytest

from gridcast import versions
from gridcast.backtest import OPERATOR, make_table
from gridcast.model import Forecaster, prepare

REGISTRY = versions.load()
GRID_CODES = ["PJM", "MISO", "ERCO", "NYIS", "ISNE"]


def scores(days, level, seed=0):
    noise = np.random.default_rng(seed).normal(0, 0.05, (days, 5))
    return pd.DataFrame(level + noise, columns=GRID_CODES)


@pytest.mark.parametrize("name", REGISTRY["versions"])
def test_every_version_still_gives_the_same_forecast(name):
    """Retrains on a small slice of real data. Fails if code or packages changed a model."""
    recipe = REGISTRY["versions"][name]["recipe"]
    t = prepare(make_table("ISNE", "2023-03-01").drop(columns=OPERATOR), recipe)
    t = t[t.day >= "2022-09-01"]
    p = Forecaster(recipe, threads=2).fit(t[t.day < "2023-02-28"]).predict(t[t.day == "2023-03-01"])
    saved = versions.MODELS / name / "known_day.json"
    if not saved.exists():  # a new version: run the tests once to record it, then commit the file
        saved.write_text(json.dumps([round(float(v), 1) for v in p]))
    assert p == pytest.approx(json.loads(saved.read_text()), rel=1e-3)


def test_every_version_has_its_scores_and_ranges():
    for name, v in REGISTRY["versions"].items():
        card = versions.card(name)
        assert card["recipe"] == v["recipe"]
        assert set(card["limits"]) == set(card["share_of_blend"]) == set(versions.ranges(name).grid) == set(GRID_CODES)


def test_a_better_model_waits_for_the_first_look():
    assert versions.judge(scores(27, 2), scores(27, 3, 1))["verdict"] == "collecting"
    done = versions.judge(scores(28, 2), scores(28, 3, 1))
    assert done["verdict"] == "passed" and done["looked_at"] == 28


def test_days_between_looks_are_not_used():
    """Winning on day 30 must not count: only days 28, 56 and 84 do."""
    new, old = scores(40, 3), scores(40, 3)
    new.iloc[28:] = 1
    r = versions.judge(new, old)
    assert r["verdict"] == "collecting" and r["next_look"] == 56


def test_a_worse_model_never_passes():
    assert versions.judge(scores(84, 3), scores(84, 2, 1))["verdict"] == "failed"


def test_one_bad_grid_blocks_a_good_average():
    new, old = scores(84, 2), scores(84, 3, 1)
    new["NYIS"] = 3.5
    assert versions.judge(new, old)["verdict"] == "failed"


def test_promotion_is_refused_until_the_trial_is_won():
    r = {"live": "v1", "beside": "v2", "beside_role": "trial", "beside_since": "2027-01-03", "history": []}
    won = {"version": "v2", "verdict": "passed", "looked_at": 28, "gain": 0.2}
    for no in (None, {**won, "verdict": "collecting"}, {**won, "version": "v3"}):
        with pytest.raises(ValueError):
            versions.change(r, "promote", "2027-02-01", no)
    with pytest.raises(ValueError):
        versions.change(r, "rollback", "2027-02-01", None)
    after = versions.change(r, "promote", "2027-02-01", won)
    assert (after["live"], after["beside"], after["beside_role"]) == ("v2", "v1", "watch")
    with pytest.raises(ValueError):  # a second press must not swap them back
        versions.change(after, "promote", "2027-02-01", won)
    back = versions.change(after, "rollback", "2027-02-20", None)
    assert back["live"] == "v1" and back["beside"] is None
    assert [h["event"] for h in back["history"]] == ["promote", "rollback"]


def test_a_disappointing_switch_is_noticed():
    assert versions.watch(scores(13, 3), scores(13, 2))["verdict"] == "collecting"
    assert versions.watch(scores(14, 3), scores(14, 2))["verdict"] == "roll back"
    assert versions.watch(scores(14, 2), scores(14, 2, 1))["verdict"] == "fine"


def test_only_days_scored_on_every_grid_count():
    rows = [(d, v, g, 2.0) for d in ("a", "b") for v in ("v1", "v2") for g in GRID_CODES]
    daily = pd.DataFrame(rows[:-1], columns=["day", "version", "grid", "ours"])
    new, old = versions.paired(daily, "v2", "v1")
    assert list(new.index) == list(old.index) == ["a"]
