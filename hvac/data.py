"""Synthetic HVAC event generator.

Same generator as the original ``work.ipynb`` cell (same RNG call order, so the
same seed gives the same events), but it also returns each user's true
parameters. Because the data is synthetic, those parameters are the ground
truth: they let us compute the best error any model could reach (see
``hvac.oracle``) and check whether period detection finds the real cycles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class UserParams:
    """The hidden parameters that generated one user's events."""

    user_id: str
    periods_min: list[float]  # the 5 cycle periods, in minutes
    amps: list[float]
    phases: list[float]
    base_temp: float
    ac_on_prob: float
    on_range: tuple[int, int]  # (min, max) ON duration, minutes, inclusive
    off_range: tuple[int, int]  # (min, max) OFF duration, minutes, inclusive
    start: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2023-01-01"))

    def temp_signal(self, times: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        """Noise-free setpoint signal at the given times (before rounding)."""
        t = (pd.to_datetime(times) - self.start) / pd.Timedelta(minutes=1)
        t = np.asarray(t, dtype=float)
        sig = np.full_like(t, self.base_temp)
        for p, a, ph in zip(self.periods_min, self.amps, self.phases):
            sig += a * np.sin(2 * np.pi * t / p + ph)
        return sig

    def on_prob(self, times: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        """True probability that an event starting at each time is ON."""
        times = pd.DatetimeIndex(pd.to_datetime(times))
        hour, month = times.hour.to_numpy(), times.month.to_numpy()
        tf = np.where(((hour >= 6) & (hour <= 9)) | ((hour >= 17) & (hour <= 22)), 1.3,
                      np.where((hour >= 23) | (hour <= 5), 0.7, 1.0))
        sf = np.where(np.isin(month, [6, 7, 8]), 1.4,
                      np.where(np.isin(month, [12, 1, 2]), 0.8, 1.0))
        return np.clip(self.ac_on_prob * tf * sf, 0.1, 0.9)


def _fan_and_mode(temp_set: float) -> tuple[str, str]:
    if temp_set <= 22:
        return "Low", "Dry"
    if temp_set >= 26:
        return "High", "Cool"
    return "Medium", "Fan"


def generate_events(num_users: int = 5, months: int = 18, start: str = "2023-01-01",
                    seed: int = 42, verbose: bool = False
                    ) -> tuple[pd.DataFrame, dict[str, UserParams]]:
    """Generate event-based HVAC data and return ``(events, params_by_user)``."""
    np.random.seed(seed)
    start_ts = pd.Timestamp(start)
    total_minutes = months * 30 * 24 * 60
    events, params = [], {}

    for i in range(num_users):
        user = f"U{str(i + 1).zfill(3)}"
        periods = [np.random.randint(20 * 60, 48 * 60 + 1),
                   np.random.randint(6 * 24 * 60, 14 * 24 * 60 + 1),
                   np.random.randint(25 * 24 * 60, 40 * 24 * 60 + 1),
                   np.random.randint(4 * 30 * 24 * 60, 6 * 30 * 24 * 60 + 1),
                   np.random.randint(10 * 30 * 24 * 60, 14 * 30 * 24 * 60 + 1)]
        amps = [np.random.uniform(2, 3.5) for _ in range(5)]
        phases = [np.random.uniform(0, 2 * np.pi) for _ in range(5)]
        base_temp = float(np.random.choice(np.arange(21, 26.5, 0.5)))
        on_prob = np.random.uniform(0.3, 0.7)
        min_on, max_on = np.random.randint(15, 61), np.random.randint(120, 301)
        min_off, max_off = np.random.randint(20, 91), np.random.randint(180, 721)

        p = UserParams(user, [float(x) for x in periods], amps, phases, base_temp, on_prob,
                       (int(min_on), int(max_on)), (int(min_off), int(max_off)), start_ts)
        params[user] = p
        if verbose:
            print(f"User {user}: ON prob={on_prob:.2f}, ON {min_on}-{max_on} min, "
                  f"OFF {min_off}-{max_off} min, periods (days)="
                  f"{[round(x / 1440, 1) for x in periods]}")

        current, minutes_left = start_ts, total_minutes
        while minutes_left > 0:
            temp = p.temp_signal(pd.DatetimeIndex([current]))[0] + np.random.normal(0, 0.2)
            temp = float(np.clip(np.round(temp * 2) / 2, 16, 30))
            prob = p.on_prob(pd.DatetimeIndex([current]))[0]

            if np.random.random() < prob:
                duration = min(np.random.randint(min_on, max_on + 1), minutes_left)
                fan, mode = _fan_and_mode(temp)
                state = 1
            else:
                duration = min(np.random.randint(min_off, max_off + 1), minutes_left)
                fan, mode, state = "Off", "Off", 0

            events.append({"user_id": user, "start_datetime": current, "temp_set": temp,
                           "fan_speed": fan, "mode": mode,
                           "duration_minutes": int(duration), "ac_state": state})
            current += pd.Timedelta(minutes=int(duration))
            minutes_left -= duration

    return pd.DataFrame(events), params
