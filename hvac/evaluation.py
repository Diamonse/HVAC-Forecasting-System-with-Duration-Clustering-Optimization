"""Splits, metrics, baselines and the ground-truth oracle."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .data import UserParams


# ---------------------------------------------------------------- splits

def rolling_origin_splits(n: int, n_folds: int = 5, test_frac: float = 0.08
                          ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window splits: train on everything before the origin, test on
    the next contiguous block. The last fold's test block ends at row ``n``.

    One 80/20 split gives a single number that depends on which few months
    happen to fall in the test set; several origins show how much it varies.
    """
    test_size = max(1, int(n * test_frac))
    first_origin = n - n_folds * test_size
    if first_origin < test_size:
        raise ValueError("Not enough rows for that many folds")
    for k in range(n_folds):
        origin = first_origin + k * test_size
        yield np.arange(origin), np.arange(origin, origin + test_size)


# ---------------------------------------------------------------- metrics

def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    """Root of the mean *squared* error (the notebook took sqrt of the MAE)."""
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def mape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    mask = y != 0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


# ---------------------------------------------------------------- baselines

def round_setpoint(x) -> np.ndarray:
    """Setpoints are on a 0.5 °C grid between 16 and 30."""
    return np.clip(np.round(np.asarray(x, float) * 2) / 2, 16, 30)


def temp_band(temp) -> np.ndarray:
    """The generator's rule from setpoint to fan speed when the AC is on."""
    temp = np.asarray(temp, float)
    return np.where(temp <= 22, "Low", np.where(temp >= 26, "High", "Medium"))


# ---------------------------------------------------------------- oracle

def oracle_temp(params: UserParams, times) -> np.ndarray:
    """Best possible setpoint prediction: the true signal, on the setpoint grid.

    The only thing it can't know is the N(0, 0.2) noise, so its error is the
    floor no model can beat on this data.
    """
    return round_setpoint(params.temp_signal(times))


def _uniform_int_cdf(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return np.clip((np.floor(x) - lo + 1) / (hi - lo + 1), 0, 1)


def oracle_duration(params: UserParams, times, ac_state=None) -> np.ndarray:
    """Best possible duration prediction under absolute error: the median of
    the true duration distribution.

    With ``ac_state`` given, the oracle knows whether the event is ON or OFF
    and predicts that uniform range's midpoint. Without it, the duration is a
    mixture of the ON and OFF ranges weighted by the true ON probability, and
    the oracle predicts the mixture's median. A forecaster never knows the
    next event's state in advance, so the second one is the fair floor.
    """
    (on_lo, on_hi), (off_lo, off_hi) = params.on_range, params.off_range
    if ac_state is not None:
        s = np.asarray(ac_state)
        return np.where(s == 1, (on_lo + on_hi) / 2, (off_lo + off_hi) / 2)
    grid = np.arange(min(on_lo, off_lo), max(on_hi, off_hi) + 1)
    p_on = params.on_prob(times)
    cdf = (p_on[:, None] * _uniform_int_cdf(grid[None, :], on_lo, on_hi)
           + (1 - p_on[:, None]) * _uniform_int_cdf(grid[None, :], off_lo, off_hi))
    return grid[np.argmax(cdf >= 0.5, axis=1)].astype(float)


def oracle_fan(params: UserParams, times) -> np.ndarray:
    """Best possible fan-speed guess: 'Off' when the AC is more likely off,
    otherwise the band of the true setpoint signal."""
    band = temp_band(oracle_temp(params, times))
    return np.where(params.on_prob(times) < 0.5, "Off", band)


def summarise(rows: list[dict], by: str = "method", metric: str = "MAE") -> pd.DataFrame:
    """Mean ± std across folds, per user and method."""
    df = pd.DataFrame(rows)
    return (df.groupby(["user", by])[metric].agg(["mean", "std"]).unstack(by)
            .swaplevel(axis=1).sort_index(axis=1))
