"""Leak-free features for one-step-ahead event forecasting.

Rule: a feature for event ``t`` may only use information available *before*
event ``t`` starts: its start time, and the values of events ``< t``.

The original notebook broke this rule with rolling windows that included the
current row (``temp_mean_3`` contained ``temp_set`` itself), so the model could
read the answer back out. Here every rolling window is applied to the series
shifted by one row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CALENDAR_COLS = ["hour", "minute", "dayofweek", "month", "week_of_year", "quarter",
                 "sin_hour", "cos_hour", "sin_dow", "cos_dow", "sin_month", "cos_month",
                 "is_morning", "is_afternoon", "is_evening", "is_night", "is_weekend"]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features derived only from ``start_datetime`` (known in advance)."""
    out = df.copy()
    ts = out["start_datetime"].dt
    out["hour"], out["minute"] = ts.hour, ts.minute
    out["dayofweek"], out["month"], out["quarter"] = ts.day_of_week, ts.month, ts.quarter
    out["week_of_year"] = ts.isocalendar().week.astype(int)
    out["sin_hour"], out["cos_hour"] = np.sin(2 * np.pi * out.hour / 24), np.cos(2 * np.pi * out.hour / 24)
    out["sin_dow"], out["cos_dow"] = np.sin(2 * np.pi * out.dayofweek / 7), np.cos(2 * np.pi * out.dayofweek / 7)
    out["sin_month"] = np.sin(2 * np.pi * (out.month - 1) / 12)
    out["cos_month"] = np.cos(2 * np.pi * (out.month - 1) / 12)
    out["is_morning"] = ((out.hour >= 6) & (out.hour < 12)).astype(int)
    out["is_afternoon"] = ((out.hour >= 12) & (out.hour < 18)).astype(int)
    out["is_evening"] = ((out.hour >= 18) & (out.hour < 22)).astype(int)
    out["is_night"] = ((out.hour >= 22) | (out.hour < 6)).astype(int)
    out["is_weekend"] = (out.dayofweek >= 5).astype(int)
    return out


def add_history_features(df_user: pd.DataFrame, max_lags: int = 5,
                         windows: tuple[int, ...] = (3, 5, 10)) -> pd.DataFrame:
    """Lag and rolling features for a single user's events, sorted by time.

    Note: events are back to back, so the time since the previous event equals
    the previous event's duration; we keep only ``prev_duration_1``.
    """
    out = df_user.sort_values("start_datetime").reset_index(drop=True).copy()
    for lag in range(1, max_lags + 1):
        out[f"prev_temp_set_{lag}"] = out["temp_set"].shift(lag)
        out[f"prev_duration_{lag}"] = out["duration_minutes"].shift(lag)
        out[f"prev_ac_state_{lag}"] = out["ac_state"].shift(lag)
    past_temp = out["temp_set"].shift(1)
    past_dur = out["duration_minutes"].shift(1)
    for w in windows:
        out[f"temp_mean_{w}"] = past_temp.rolling(w, min_periods=1).mean()
        out[f"temp_std_{w}"] = past_temp.rolling(w, min_periods=2).std()
        out[f"duration_mean_{w}"] = past_dur.rolling(w, min_periods=1).mean()
        out[f"duration_std_{w}"] = past_dur.rolling(w, min_periods=2).std()
    # Local slope: helps a tree extrapolate a smooth cycle one step forward.
    out["temp_diff_1"] = out["prev_temp_set_1"] - out["prev_temp_set_2"]
    return out


def history_cols(max_lags: int = 5, windows: tuple[int, ...] = (3, 5, 10)) -> list[str]:
    cols = []
    for lag in range(1, max_lags + 1):
        cols += [f"prev_temp_set_{lag}", f"prev_duration_{lag}", f"prev_ac_state_{lag}"]
    for w in windows:
        cols += [f"temp_mean_{w}", f"temp_std_{w}", f"duration_mean_{w}", f"duration_std_{w}"]
    return cols + ["temp_diff_1"]


def build_user_frame(df_events: pd.DataFrame, user_id: str, max_lags: int = 5) -> pd.DataFrame:
    """Calendar + history features for one user, rows with missing history dropped."""
    df_user = df_events[df_events["user_id"] == user_id]
    frame = add_history_features(add_calendar_features(df_user), max_lags=max_lags)
    return frame.dropna(subset=history_cols(max_lags)).reset_index(drop=True)
