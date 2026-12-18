"""Finding cycles in unevenly spaced events, and forecasting with them.

The original notebook ran autocorrelation on the event index, which assumes
events are evenly spaced in time. They aren't (durations range from minutes
to hours), so a lag of "10 events" doesn't correspond to a fixed time. The
Lomb–Scargle periodogram fits sines directly at the real event times, so it
handles uneven spacing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, lombscargle
from statsmodels.tsa.seasonal import STL


def minutes_since(times, start) -> np.ndarray:
    return np.asarray((pd.to_datetime(times) - pd.Timestamp(start)) / pd.Timedelta(minutes=1), float)


def lomb_scargle_periods(t_min: np.ndarray, y: np.ndarray, n_peaks: int = 5,
                         min_period_min: float = 10 * 60, max_period_min: float | None = None,
                         n_grid: int = 20000) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Top ``n_peaks`` periods (minutes) by Lomb–Scargle power.

    Returns ``(periods, grid_periods, power)``. The longest period searched
    defaults to the span of the data: a cycle longer than the data can't be
    told apart from a trend.
    """
    span = t_min.max() - t_min.min()
    max_period_min = max_period_min or span
    periods_grid = np.geomspace(min_period_min, max_period_min, n_grid)
    power = lombscargle(t_min, y - y.mean(), 2 * np.pi / periods_grid, normalize=True)
    peaks, _ = find_peaks(power)
    top = peaks[np.argsort(power[peaks])[::-1][:n_peaks]]
    return sorted(periods_grid[top].tolist()), periods_grid, power


def match_periods(found: list[float], true: list[float], tol: float = 0.1) -> list[dict]:
    """For each true period, the closest found period and whether it's within
    ``tol`` relative error."""
    rows = []
    for p in true:
        best = min(found, key=lambda f: abs(f - p)) if found else np.nan
        err = abs(best - p) / p
        rows.append({"true_days": p / 1440, "found_days": best / 1440,
                     "rel_error": err, "recovered": bool(err <= tol)})
    return rows


class HarmonicRegression:
    """Least-squares fit of sines at given periods, plus a constant.

    If the periods are right, this model can be extrapolated any distance
    ahead, unlike lag-based models which need recent values.
    """

    def __init__(self, periods_min: list[float]):
        self.periods = list(periods_min)

    def _design(self, t: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(t)]
        for p in self.periods:
            cols += [np.sin(2 * np.pi * t / p), np.cos(2 * np.pi * t / p)]
        return np.column_stack(cols)

    def fit(self, t: np.ndarray, y: np.ndarray) -> "HarmonicRegression":
        self.coef_, *_ = np.linalg.lstsq(self._design(t), y, rcond=None)
        return self

    def predict(self, t: np.ndarray) -> np.ndarray:
        return self._design(t) @ self.coef_


def mlsf_forecast(train_events: pd.DataFrame, h: int) -> np.ndarray:
    """The original notebook's "MLSF": three chained STL fits at 'daily',
    'weekly' and 'monthly' periods counted in events, then each seasonal
    component repeated forward. Kept as-is (minus prints) so it can be scored
    fairly against the other methods.
    """
    y = train_events["temp_set"].to_numpy(float)
    if len(y) < 20:
        return np.full(h, y.mean())
    hours = (train_events["start_datetime"].max() - train_events["start_datetime"].min()
             ).total_seconds() / 3600
    per_hour = len(y) / hours
    periods = [min(max(1, int(per_hour * 24 * d)), len(y) // 2) for d in (1, 7, 30)]
    resid, seasonals, trend = y, [], None
    for p in periods:
        if p > 1:
            fit = STL(resid, period=p).fit()
            seasonals.append((p, fit.seasonal))
            resid, trend = fit.resid, fit.trend
    if trend is None:
        trend = resid
    fc = np.full(h, np.mean(trend))
    for p, s in seasonals:
        fc += np.tile(s[-p:], int(np.ceil(h / p)))[:h]
    return np.clip(fc, y.min(), y.max())
