"""The textbook forecasting methods, tested under the same rules as our model.

Each one sees the last 8 weeks of demand up to 12:00 UTC on day D-1 and must predict every
hour of day D, 17 to 42 hours ahead. SARIMAX and VARX also see the weather forecast.
Order choices are ordinary defaults, not tuned, so treat these as reasonable
first attempts rather than the best each family can do. VARMA is left out: with
five grids its fitting is slow and often does not converge.
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR, ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.statespace.sarimax import SARIMAX

HISTORY = 56 * 24
STEPS = 42

ORDERS = {
    "Moving average (MA)": dict(order=(0, 0, 2), trend="c"),
    "ARMA": dict(order=(2, 0, 2), trend="c"),
    "ARIMA": dict(order=(2, 1, 2)),
    "SARIMA": dict(order=(2, 0, 1), seasonal_order=(0, 1, 1, 24)),
    "SARIMAX (with weather)": dict(order=(2, 0, 1), seasonal_order=(0, 1, 1, 24)),
}


def exogenous(table: pd.DataFrame) -> pd.DataFrame:
    """Heating, cooling and day-type inputs from the day-ahead weather forecast."""
    t = table.set_index("hour_utc")
    return pd.DataFrame(
        {
            "cooling": (t.temp_mean_6h - 18).clip(lower=0) / 10,
            "heating": (15 - t.temp_mean_6h).clip(lower=0) / 10,
            "weekend": (t.day_type >= 5).astype(float),
        }
    )


def one_grid(demand: pd.Series, table: pd.DataFrame, days) -> pd.DataFrame:
    """Forecasts from every single-series method, one row per hour."""
    warnings.filterwarnings("ignore")
    y_all, x_all = demand.interpolate(limit_direction="both"), exogenous(table).ffill().bfill()
    params, month, out = {}, None, []
    for day in days:
        cutoff = day - pd.Timedelta(hours=12)
        y = y_all[:cutoff].iloc[-HISTORY:].asfreq("h")
        scale = y.mean()
        y = y / scale
        ahead = pd.date_range(cutoff + pd.Timedelta(hours=1), periods=STEPS, freq="h")
        x, x_new = x_all.reindex(y.index).ffill().bfill(), x_all.reindex(ahead).ffill()
        f = {
            "Same hour last week": y_all.reindex(ahead - pd.Timedelta(days=7)).values / scale,
            "Autoregression (AR)": AutoReg(y, lags=[*range(1, 25), 168]).fit().forecast(STEPS).values,
            "Simple smoothing (SES)": SimpleExpSmoothing(y, initialization_method="heuristic").fit().forecast(STEPS).values,
        }
        refit = (day.year, day.month) != month
        month = (day.year, day.month)
        for name, spec in ORDERS.items():
            has_x = "weather" in name
            model = SARIMAX(y, exog=x if has_x else None, enforce_stationarity=False,
                            enforce_invertibility=False, **spec)
            if refit:  # parameters once a month, state updated every day
                params[name] = model.fit(disp=0, maxiter=40).params
            f[name] = model.filter(params[name]).forecast(STEPS, exog=x_new if has_x else None).values
        hw = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                  seasonal_periods=168, initialization_method="heuristic")
        if refit:
            fitted = hw.fit(method="L-BFGS-B")
            params["hw"] = {k: fitted.params[k] for k in
                            ("smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend")}
        f["Holt-Winters"] = hw.fit(**params["hw"], optimized=False).forecast(STEPS).values
        out.append(pd.DataFrame(f, index=ahead) * scale)
        out[-1]["day"] = day
    return pd.concat(out).rename_axis("hour_utc").reset_index()


def all_grids(demands: pd.DataFrame, exogs: dict, days) -> pd.DataFrame:
    """VAR and VARX: all five grids forecast together."""
    y_all, out = demands.interpolate(limit_direction="both"), []
    x_all = pd.concat({g: x[["cooling", "heating"]] for g, x in exogs.items()}, axis=1)
    x_all.columns = ["_".join(c) for c in x_all.columns]
    x_all["weekend"] = next(iter(exogs.values())).weekend
    x_all = x_all.ffill().bfill()
    for day in days:
        cutoff = day - pd.Timedelta(hours=12)
        y = y_all[:cutoff].iloc[-HISTORY:]
        scale = y.mean()
        y = y / scale
        ahead = pd.date_range(cutoff + pd.Timedelta(hours=1), periods=STEPS, freq="h")
        x, x_new = x_all.reindex(y.index).ffill().bfill(), x_all.reindex(ahead).ffill()
        # In summer "heating" is zero almost always; a few odd hours would give it a wild weight.
        used = x.columns[(x != 0).mean() > 0.1]
        x, x_new = x[used], x_new[used]
        for name, ex, ex_new in [("VAR", None, None), ("VARX (with weather)", x, x_new)]:
            fit = VAR(y, exog=ex).fit(24)
            p = fit.forecast(y.values[-24:], STEPS, exog_future=None if ex is None else ex_new.values)
            w = pd.DataFrame(p * scale.values, index=ahead, columns=y.columns)
            out.append(w.rename_axis("hour_utc").reset_index().melt("hour_utc", var_name="grid")
                       .assign(method=name, day=day))
    return pd.concat(out)
