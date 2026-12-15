import numpy as np
import pandas as pd

from forecast import H, LAGS, baselines, features, mase, smape


def test_smape_bounds():
    y = np.array([10.0, 20.0, 0.0])
    assert smape(y, y) == 0.0
    assert np.isclose(smape(np.array([100.0]), np.array([0.0])), 200.0)
    # Both zero counts as a perfect forecast, not a division by zero.
    assert smape(np.array([0.0]), np.array([0.0])) == 0.0


def test_mase_of_the_seasonal_naive_scale_is_one():
    rng = np.random.default_rng(0)
    history = rng.uniform(100, 200, 70)
    # Forecasting the last week with the week before it reproduces the
    # in-sample seasonal-naive error exactly when that error is constant.
    flat = np.tile(np.arange(7.0), 10) + np.repeat(np.arange(10.0), 7)  # each week +1
    assert np.isclose(mase(flat[-7:], flat[-14:-7], flat), 1.0)
    assert mase(history[-7:], history[-7:], history) == 0.0


def test_baselines_have_horizon_length_and_weekly_structure():
    hist = np.arange(800, dtype=float)
    out = baselines(hist)
    assert all(len(v) == H for v in out.values())
    assert np.array_equal(out["seasonal_naive_weekly"], np.tile(hist[-7:], H // 7))
    assert np.all(out["naive_last_value"] == hist[-1])


def test_features_never_use_the_last_h_days():
    # Every lag must be at least the horizon, or the direct model would
    # peek at values it cannot know when forecasting.
    assert min(LAGS) >= H
    dates = pd.date_range("2020-01-01", periods=900, freq="D")
    series = pd.Series(np.arange(900, dtype=float), index=dates)
    df = features(series, dates)
    day = 800
    # The series value equals its index, so any feature computed from
    # recent data would reveal itself as a value above day - H.
    row = df.iloc[day].drop(["dow", "doy", "month"])
    assert np.nanmax(row.to_numpy(dtype=float)) <= day - H
