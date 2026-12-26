"""Weather forecasts exactly as they were issued, from NOAA's GFS and HRRR models.

Backtests that use the weather that *actually happened* look better than any real
forecast could. This module reads the archived 06:00 UTC run from the morning
before the target day, which is what a live forecast would have had.

Source: dynamical.org's copies of both on AWS Open Data (CC BY 4.0). No key needed.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .grids import GRIDS

RUN_HOUR = 6
GFS = ("dynamical-noaa-gfs", "noaa-gfs-forecast/v0.2.7.icechunk")
HRRR = ("dynamical-noaa-hrrr", "noaa-hrrr-forecast-48-hour/v0.1.0.icechunk")
MAX_LEAD_HOURS = {GFS: 54, HRRR: 48}  # both reach the end of the next local day
VARIABLES = {
    GFS: {
        "temperature_2m": "temp",
        "relative_humidity_2m": "rh",
        "downward_short_wave_radiation_flux_surface": "solar",
    },
    HRRR: {
        "temperature_2m": "temp",
        "downward_short_wave_radiation_flux_surface": "solar",
    },
}


def _open(source):
    import icechunk
    import xarray as xr

    bucket, prefix = source
    repo = icechunk.Repository.open(
        icechunk.s3_storage(bucket=bucket, prefix=prefix, region="us-west-2", anonymous=True)
    )
    return xr.open_zarr(repo.readonly_session("main").store, chunks=None)


def _points():
    rows = [(g.code, *p) for g in GRIDS.values() for p in g.points]
    return pd.DataFrame(rows, columns=["grid", "lat", "lon", "weight"])


def hourly_solar(running: np.ndarray, valid: pd.DatetimeIndex) -> np.ndarray:
    """GFS reports sunlight as an average since the last 00, 06, 12 or 18 UTC. Undo that.

    Left alone, this smears the afternoon sun into the evening and ruins midday forecasts
    in places with a lot of rooftop solar.
    """
    k = ((valid.hour.values - 1) % 6 + 1)[:, None]
    before = np.vstack([np.zeros((1, running.shape[1])), running[:-1]])
    return np.clip(np.where(k == 1, running, k * running - (k - 1) * before), 0, None)


def _gfs_values(run, var, points):
    """(hour, point) values from the 0.25 degree global model."""
    lat_i = np.rint((90 - points.lat.values) / 0.25).astype(int)
    lon_i = np.rint((points.lon.values + 180) / 0.25).astype(int)
    out = np.full((run.sizes["lead_time"], len(points)), np.nan)
    # Read one storage chunk's worth of longitudes at a time: fewer downloads.
    for block in np.unique(lon_i // 121):
        idx = np.where(lon_i // 121 == block)[0]
        la, lo = lat_i[idx], lon_i[idx]
        box = run[var].isel(
            latitude=slice(la.min(), la.max() + 1), longitude=slice(lo.min(), lo.max() + 1)
        ).values
        out[:, idx] = box[:, la - la.min(), lo - lo.min()]
    return out


def _hrrr_values(run, var, points):
    """(hour, point) averages over about 15 km from the 3 km US model."""
    out = np.full((run.sizes["lead_time"], len(points)), np.nan)
    for _, idx in points.groupby([points.y // 265, points.x // 300]).indices.items():
        y, x = points.y.values[idx], points.x.values[idx]
        box = run[var].isel(y=slice(y.min() - 2, y.max() + 3), x=slice(x.min() - 2, x.max() + 3)).values
        for i, yy, xx in zip(idx, y - y.min(), x - x.min()):
            out[:, i] = box[:, yy : yy + 5, xx : xx + 5].mean(axis=(1, 2))
    return out


def _locate(ds, points):
    """Nearest HRRR cell for each point (its map is not a plain latitude and longitude grid)."""
    la, lo = ds.latitude.values, ds.longitude.values
    cells = [
        np.unravel_index(np.argmin((la - a) ** 2 + ((lo - b) * np.cos(np.radians(a))) ** 2), la.shape)
        for a, b in zip(points.lat, points.lon)
    ]
    return points.assign(y=[c[0] for c in cells], x=[c[1] for c in cells])


def _read_run(ds, issue_date, points, source):
    """Weighted hourly weather for every grid from one model run."""
    init = pd.Timestamp(issue_date) + pd.Timedelta(hours=RUN_HOUR)
    run = ds.sel(init_time=init).isel(lead_time=slice(0, MAX_LEAD_HOURS[source] + 1))
    valid = init + pd.to_timedelta(run.lead_time.values)
    out = {}
    for var, short in VARIABLES[source].items():
        if source == GFS:
            values = _gfs_values(run, var, points)
            out[short] = hourly_solar(values, valid) if short == "solar" else values
        else:
            values = _hrrr_values(run, var, points)
            if short == "solar":  # a snapshot each hour: average the two ends of the hour
                values[1:] = (values[1:] + values[:-1]) / 2
            out[short] = values
    frames = []
    for code, idx in points.groupby("grid").indices.items():
        w = points.weight.values[idx] / points.weight.values[idx].sum()
        f = pd.DataFrame({k: v[:, idx] @ w for k, v in out.items()})
        f.insert(0, "valid_utc", valid)
        f.insert(0, "grid", code)
        frames.append(f)
    res = pd.concat(frames)
    res.insert(0, "issue_date", pd.Timestamp(issue_date))
    return res


def update(path: Path, start, end, source=GFS, workers=24, log=print) -> pd.DataFrame:
    """Download any runs issued from `start` to `end` that `path` does not have yet."""
    path = Path(path)
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    ds, points = _open(source), _points()
    if source == HRRR:
        points = _locate(ds, points)
    runs = pd.DatetimeIndex(ds.init_time.values)
    runs = runs[runs.hour == RUN_HOUR].normalize()
    want = runs[(runs >= pd.Timestamp(start)) & (runs <= pd.Timestamp(end))]
    if len(have):
        want = want.difference(pd.DatetimeIndex(have.issue_date.unique()))
    parts, failed = [have] if len(have) else [], []

    def save():
        out = pd.concat(parts, ignore_index=True).sort_values(["grid", "issue_date", "valid_utc"])
        path.parent.mkdir(parents=True, exist_ok=True)
        out.reset_index(drop=True).to_parquet(path)
        return out

    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(_read_run, ds, d, points, source): d for d in want}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                parts.append(job.result().dropna())
            except Exception as err:  # one bad run must not lose the others
                failed.append((jobs[job], err))
            if n % 100 == 0:
                log(f"weather: {n}/{len(want)} runs, {len(failed)} failed")
            if n % 500 == 0:
                save()
    if failed:
        log(f"weather: {len(failed)} runs failed, first: {failed[0]}")
    return save() if parts else have


def load(gfs: Path, hrrr: Path) -> pd.DataFrame:
    """Average the two models where both exist. Two opinions beat one on the check year."""
    keys = ["grid", "issue_date", "valid_utc"]
    m = pd.read_parquet(gfs).merge(pd.read_parquet(hrrr), on=keys, how="left", suffixes=("", "_hrrr"))
    vapour = m.rh * np.exp(17.625 * m.temp / (243.04 + m.temp))  # moisture stays as GFS had it
    for c in ("temp", "solar"):
        m[c] = m[[c, f"{c}_hrrr"]].mean(axis=1)
    m["rh"] = (vapour / np.exp(17.625 * m.temp / (243.04 + m.temp))).clip(1, 100)
    return m[[*keys, "temp", "rh", "solar"]]
