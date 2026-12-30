"""The daily run's safety checks and the assistant's tools, without the network."""

import json

import numpy as np
import pandas as pd
import pytest

from gridcast import daily, demand, tools
from gridcast.grids import GRIDS


def test_forecasts_cannot_be_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(daily, "FORECASTS", tmp_path)
    daily.write_once({"day": "2027-01-01", "x": 1})
    with pytest.raises(FileExistsError):
        daily.write_once({"day": "2027-01-01", "x": 2})
    assert json.loads((tmp_path / "2027-01-01.json").read_text())["x"] == 1


def test_refuses_to_forecast_a_day_that_started():
    with pytest.raises(daily.TooLate):
        daily.issue(pd.Timestamp("2027-01-01"), pd.Timestamp("2027-01-01T04:00"), None, None)


def test_a_late_start_still_forecasts_the_next_us_day():
    tomorrow = pd.Timestamp("2027-01-02")
    for now in ("2027-01-01T14:00", "2027-01-01T23:59", "2027-01-02T00:14", "2027-01-02T03:59"):
        assert daily.target_day(pd.Timestamp(now)) == tomorrow
    for now in ("2027-01-02T04:00", "2027-01-02T13:59"):
        with pytest.raises(daily.TooEarly):
            daily.target_day(pd.Timestamp(now))


def _two_sources(shift):
    hours = pd.date_range("2027-01-01", periods=200, freq="h")
    wave = 1000 + 200 * np.sin(np.arange(200) / 24 * 6.28)
    old = pd.concat([pd.DataFrame({"grid": g, "hour_utc": hours, "demand": wave, "operator_raw": wave}) for g in GRIDS])
    return old, old.assign(hour_utc=old.hour_utc + pd.Timedelta(hours=shift))


def test_stops_if_the_two_demand_sources_disagree():
    daily.check_overlap(*_two_sources(0))
    with pytest.raises(RuntimeError, match="differ"):
        daily.check_overlap(*_two_sources(5))


def test_reads_eia_replies_and_pages():
    class Reply:
        status_code = 200
        def __init__(self, rows): self.rows = rows
        def json(self): return {"response": {"data": self.rows}}

    row = {"period": "2027-01-01T05", "respondent": "PJM", "type": "D", "value": "91000"}
    pages, asked = [[row] * 5000, [{**row, "type": "DF", "value": "90000"}]], []
    def get(url, params, timeout):
        asked.append(dict(params)["offset"])
        return Reply(pages[len(asked) - 1])

    d = demand.from_eia("2027-01-01", "2027-01-02", key="k", get=get)
    assert asked == [0, 5000]
    assert d.iloc[0].to_dict() == {"grid": "PJM", "hour_utc": pd.Timestamp("2027-01-01T05"),
                                   "demand": 91000, "operator_raw": 90000}


def test_errors_never_show_the_key():
    class Bad: status_code = 403
    with pytest.raises(RuntimeError) as e:
        demand.from_eia("2027-01-01", "2027-01-02", key="SECRET", get=lambda *a, **k: Bad())
    assert "SECRET" not in str(e.value)


def test_a_slow_eia_is_asked_again():
    import requests

    class Good:
        status_code = 200
        def json(self): return {"response": {"data": [
            {"period": "2027-01-01T05", "respondent": "PJM", "type": "D", "value": "91000"}]}}
    class Busy: status_code = 503

    replies, waits = [requests.ReadTimeout("SECRET"), Busy(), Good()], []
    def get(*a, **k):
        r = replies.pop(0)
        if isinstance(r, Exception): raise r
        return r
    assert len(demand.from_eia("2027-01-01", "2027-01-02", key="SECRET", get=get, wait=waits.append)) == 1
    assert waits == [30, 60]

    def down(*a, **k): raise requests.ConnectionError("url with SECRET")
    with pytest.raises(RuntimeError) as e:
        demand.from_eia("2027-01-01", "2027-01-02", key="SECRET", get=down, wait=waits.append)
    assert "SECRET" not in str(e.value)


def test_merge_keeps_numbers_over_blanks():
    t = pd.Timestamp("2027-01-01")
    old = pd.DataFrame([["PJM", t, 5.0, 6.0]], columns=demand.COLUMNS)
    new = pd.DataFrame([["PJM", t, 7.0, np.nan]], columns=demand.COLUMNS)
    assert demand.merge(old, new).iloc[0, 2:].tolist() == [7.0, 6.0]


def test_cleaning_removes_zeros_and_spikes_only():
    s = pd.Series([100, 102, 0, 104, 300, 106, 104, 101.0])
    assert demand.clean(s).isna().tolist() == [False, False, True, False, True, False, False, False]


def test_pjm_forecast_is_moved_one_hour_later(tmp_path):
    hours = pd.date_range("2027-01-01", periods=6, freq="h")
    d = pd.concat([pd.DataFrame({"grid": g, "hour_utc": hours, "demand": 100.0,
                                 "operator_raw": np.arange(100, 106.0)}) for g in ("PJM", "MISO")])
    d.to_parquet(tmp_path / "d.parquet")
    h = demand.load(tmp_path / "d.parquet")
    assert h["PJM"].operator.iloc[1] == 100 and h["MISO"].operator.iloc[1] == 101


def test_tools_give_the_saved_numbers():
    saved = json.loads((tools.RESULTS / "backtest.json").read_text())["grids"]
    assert tools.get_backtest("ercot")["our_error_pct"] == saved["ERCO"]["ours"]
    day = tools.get_past_day("PJM", "2026-07-15")
    assert len(day["hours"]) == 24
    with pytest.raises(ValueError, match="Choose from"):
        tools.get_backtest("Narnia")


def test_forecast_tool_finds_the_peak(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="No live forecasts"):
        tools.get_forecast("PJM")
    (tmp_path / "forecasts").mkdir()
    g = {"local_hour": [0, 1, 2], "forecast": [5, 9, 7], "low": [4, 8, 6], "high": [6, 10, 8], "temp_c": [1, 1, 1]}
    (tmp_path / "forecasts" / "2027-01-01.json").write_text(
        json.dumps({"day": "2027-01-01", "issued_at": "2026-12-31T14:20Z", "grids": {"PJM": g}}))
    f = tools.get_forecast("pjm")
    assert f["peak"]["local_hour"] == 1 and f["total_mwh"] == 21


def test_assistant_server_offers_every_tool():
    import asyncio
    from gridcast.server import mcp
    assert {t.name for t in asyncio.run(mcp.list_tools())} == {f.__name__ for f in tools.TOOLS}


def test_assistant_hears_why_a_question_failed():
    import asyncio
    from mcp.server.mcpserver.exceptions import ToolError
    from gridcast.server import mcp
    with pytest.raises(ToolError, match="Choose from"):
        asyncio.run(mcp.call_tool("get_backtest", {"grid": "Narnia"}))


def test_live_scores_match_the_replay(tmp_path, monkeypatch):
    """Feed replayed forecasts through the live scorer: both must give the same errors."""
    test = pd.read_parquet(daily.RESULTS / "backtest_hourly.parquet")
    test = test[(test.day == "2026-11-20")].sort_values("hour_utc")
    as_ints = lambda s: s.round().astype(int).tolist()
    grids = {c: {"hour_utc": [f"{h:%Y-%m-%dT%H:%MZ}" for h in r.hour_utc], "local_hour": r.hour.tolist(),
                 "forecast": as_ints(r.ours), "low": as_ints(r.low), "high": as_ints(r.high)}
             for c, r in test.groupby("grid")}
    monkeypatch.setattr(daily, "FORECASTS", tmp_path)
    daily.write_once({"day": "2026-11-20", "grids": grids})
    history = demand.load(daily.DATA / "demand.parquet")
    _, early = daily.compare(history, pd.Timestamp("2026-11-21T15:00"))
    assert early.empty  # not settled yet
    _, scored = daily.compare(history, pd.Timestamp("2026-11-22T15:00"))
    for row in scored.itertuples():
        r = test[test.grid == row.grid]
        for name in ("ours", "combined", "operator_fair"):
            expected = ((r[name] - r.demand).abs() / r.demand).mean() * 100
            assert getattr(row, name) == pytest.approx(expected, abs=0.02)
    assert len(scored) == len(GRIDS)
