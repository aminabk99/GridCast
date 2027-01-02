"""Alerts must open when something is wrong, stay quiet when it is not, and close afterwards."""

import json

import numpy as np
import pandas as pd
import pytest

from gridcast import daily, monitor
from gridcast.grids import GRIDS

REGISTRY = {"live": "v1", "beside": None, "checked_since": "2027-01-01"}
NOW = pd.Timestamp("2027-01-22T15:00")


def scored(n=20, **change):
    days = [f"{d:%Y-%m-%d}" for d in pd.date_range("2027-01-01", periods=n)]
    return pd.DataFrame([{"grid": g, "day": d, "version": "v1", "ours": 2.0, "operator_fair": 2.0,
                          "lean": 0.1, "inside": 85.0, "on_time": 1.0, "if_earlier": 2.0, "if_later": 2.0, **(change if g == "PJM" else {})} for g in GRIDS for d in days])


def run(table, issued=None):
    issued = issued or [f"{d:%Y-%m-%d}" for d in pd.date_range("2027-01-01", "2027-01-23")]
    return monitor.report(table, REGISTRY, {}, issued, NOW)


def test_quiet_when_all_is_normal():
    assert run(scored())["alerts"] == []


@pytest.mark.parametrize("key,change", [("error-PJM", {"ours": 30.0, "operator_fair": 30.0}), ("behind-PJM", {"ours": 3.5, "operator_fair": 0.5}),
                                        ("timing-PJM", {"on_time": 2.5}), ("lean-PJM", {"lean": -9.0}), ("range-PJM", {"inside": 20.0})])
def test_each_problem_opens_its_own_alert(key, change):
    assert [a["key"] for a in run(scored(**change))["alerts"]] == [key]


def test_a_clock_mistake_is_seen_from_hourly_rows():
    hours = pd.date_range("2027-01-01", periods=24 * 7, freq="h")
    real = pd.Series(1000 + 200 * np.sin(np.arange(len(hours)) / 24 * 6.28))
    rows = pd.DataFrame({"grid": "PJM", "day": hours.normalize(), "hour_utc": hours, "demand": real,
                         "operator_fair": real, "low": 0, "high": 9999})
    timing = lambda ours: monitor.signals(monitor.measure(rows.assign(ours=ours))).timing.iloc[-1]
    assert timing(real * 1.01) < 1 < timing(real.shift(1))


def test_says_nothing_before_there_are_enough_days():
    r = run(scored(6, ours=30.0))
    assert r["alerts"] == [] and r["grids"]["PJM"]["checks"]["error"]["state"] == "collecting"


def test_another_versions_misses_do_not_count():
    other = scored(ours=30.0).assign(version="v2")
    assert run(pd.concat([scored(), other]))["alerts"] == []


def test_a_missing_day_is_reported():
    issued = [f"{d:%Y-%m-%d}" for d in pd.date_range("2027-01-01", "2027-01-23") if d.day != 20]
    assert run(scored(), issued)["missing"] == ["2027-01-20"]
    # Just after midnight UTC it is still the evening before in the US.
    assert monitor.missing_days(["2027-01-01"], pd.Timestamp("2027-01-02T02:00"), "2027-01-01") == []


def test_input_check_notices_a_cold_fortnight():
    hours = pd.date_range("2022-01-01", "2025-01-20T23:00", freq="h")
    rng, t = np.random.default_rng(0), pd.DataFrame({"day": hours.normalize()})
    for name in monitor.INPUTS:
        t[name] = rng.normal(10, 3, len(t))
    day = pd.Timestamp("2025-01-20")
    usual = monitor.input_shift(t, day)
    t.loc[t.day > day - pd.Timedelta(days=14), "temp"] -= 6
    cold = monitor.input_shift(t, day)
    assert usual["temp"] < 0.2 < 1 < cold["temp"] and cold["solar"] == usual["solar"]


class FakeGitHub:
    def __init__(self):
        self.open, self.made = [], 0

    def __call__(self, *a):
        if a[:2] == ("issue", "list"):
            return json.dumps(self.open)
        if a[:2] == ("issue", "create"):
            self.made += 1
            self.open.append({"number": self.made, "body": a[a.index("--body") + 1]})
        if a[:2] == ("issue", "close"):
            self.open = [i for i in self.open if str(i["number"]) != a[2]]
        return ""


def test_one_issue_per_problem_closed_when_it_ends():
    gh, bad = FakeGitHub(), run(scored(ours=30.0, operator_fair=30.0))
    monitor.sync_issues(bad, gh)
    monitor.sync_issues(bad, gh)
    assert gh.made == 1
    monitor.sync_issues({"alerts": [], "near": ["error-PJM"]}, gh)  # still close to the limit
    assert len(gh.open) == 1
    monitor.sync_issues({"alerts": [], "near": []}, gh)
    assert gh.open == []


def setup_day(tmp_path, monkeypatch, issue):
    for name in ("FORECASTS", "TRIALS"):
        monkeypatch.setattr(daily, name, tmp_path / name)
    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(daily, "DATA", tmp_path)
    for f in ("gfs", "hrrr"):
        pd.DataFrame({"issue_date": [pd.Timestamp("2027-01-01")]}).to_parquet(tmp_path / f"{f}.parquet")
    monkeypatch.setattr(daily.weather, "update", lambda *a, **k: None)
    monkeypatch.setattr(daily.weather, "load", lambda *a: None)
    monkeypatch.setattr(daily, "make_tables", lambda *a: {})
    monkeypatch.setattr(daily, "check_inputs", lambda *a: 1 / 0)
    monkeypatch.setattr(daily, "issue", issue)
    todo = [("v1", daily.FORECASTS), ("v2", daily.TRIALS)]
    return daily.make_forecasts(pd.Timestamp("2027-01-02"), None, todo, tmp_path)


def test_a_broken_trial_cannot_stop_the_real_forecast(tmp_path, monkeypatch, capsys):
    def issue(day, now, tables, name):
        if name == "v2":
            raise RuntimeError("trial broke")
        return {"day": "2027-01-02", "version": name}
    assert setup_day(tmp_path, monkeypatch, issue) is None
    assert json.loads((tmp_path / "FORECASTS" / "2027-01-02.json").read_text())["version"] == "v1"
    assert not (tmp_path / "TRIALS").exists()
    assert "trial broke" in capsys.readouterr().out


def test_a_broken_real_forecast_is_not_hidden(tmp_path, monkeypatch):
    def issue(*a):
        raise RuntimeError("weather is missing")
    with pytest.raises(RuntimeError, match="weather"):
        setup_day(tmp_path, monkeypatch, issue)
