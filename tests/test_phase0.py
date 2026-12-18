import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hvac.data import generate_events
from hvac.evaluation import (mae, oracle_duration, rmse, rolling_origin_splits)
from hvac.features import add_calendar_features, add_history_features, history_cols
from hvac.periods import HarmonicRegression, lomb_scargle_periods

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_GENERATOR_COMMIT = "ada2d0c"  # work.ipynb as first published


@pytest.fixture(scope="module")
def events():
    df, params = generate_events(num_users=2, months=3)
    return df, params


def test_generator_matches_original_notebook():
    """hvac.data must produce exactly the events the original cell produced."""
    import subprocess
    res = subprocess.run(["git", "show", f"{ORIGINAL_GENERATOR_COMMIT}:work.ipynb"],
                         cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:  # not a git checkout, or a shallow clone without that commit
        pytest.skip(f"commit {ORIGINAL_GENERATOR_COMMIT} not available")
    nb_json = res.stdout
    cell = "".join(json.loads(nb_json)["cells"][3]["source"])
    cell = cell.replace("num_users=5, months=18)\nprint", "num_users=2, months=3)\nprint")
    ns = {"np": np, "pd": pd}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(cell, ns)
    original = ns["df_events"]
    new, _ = generate_events(num_users=2, months=3)
    pd.testing.assert_frame_equal(original.reset_index(drop=True), new, check_dtype=False)


def test_history_features_do_not_see_the_current_row(events):
    """Changing event t's own values must not change event t's features."""
    df, _ = events
    user = df[df.user_id == "U001"].sort_values("start_datetime").reset_index(drop=True)
    t = 50
    changed = user.copy()
    changed.loc[t, ["temp_set", "duration_minutes", "ac_state"]] = [99.0, 9999, 1 - user.loc[t, "ac_state"]]
    cols = history_cols()
    a = add_history_features(add_calendar_features(user)).loc[t, cols]
    b = add_history_features(add_calendar_features(changed)).loc[t, cols]
    pd.testing.assert_series_equal(a, b)


def test_rolling_origin_splits_are_ordered_and_disjoint():
    folds = list(rolling_origin_splits(1000, n_folds=5, test_frac=0.1))
    assert len(folds) == 5
    for tr, te in folds:
        assert tr.max() < te.min()
        assert len(np.intersect1d(tr, te)) == 0
    assert folds[-1][1][-1] == 999


def test_rmse_is_root_mean_squared_error():
    y, p = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert rmse(y, p) == pytest.approx(np.sqrt(12.5))
    assert mae(y, p) == pytest.approx(3.5)


def test_oracle_duration(events):
    df, params = events
    p = params["U001"]
    times = df.start_datetime.iloc[:10]
    on = oracle_duration(p, times, ac_state=np.ones(10))
    assert np.allclose(on, sum(p.on_range) / 2)
    mixed = oracle_duration(p, times)
    assert np.all((mixed >= min(p.on_range[0], p.off_range[0]))
                  & (mixed <= max(p.on_range[1], p.off_range[1])))


def test_lomb_scargle_and_harmonic_regression_recover_a_planted_sine():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 60 * 1440, 2000))  # uneven times over 60 days
    y = 3 * np.sin(2 * np.pi * t / 1800) + rng.normal(0, 0.1, t.size)
    found, *_ = lomb_scargle_periods(t, y, n_peaks=1)
    assert found[0] == pytest.approx(1800, rel=0.01)
    hr = HarmonicRegression(found).fit(t, y)
    assert mae(y, hr.predict(t)) < 0.2
