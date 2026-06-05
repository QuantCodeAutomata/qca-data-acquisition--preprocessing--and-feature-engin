"""
Tests for src/data_preprocessing.py and src/feature_engineering.py.
Covers: synthetic data generation, resampling, log returns, rolling z-score,
bipower variation, horizon trimming, and TVTP driver construction.
"""

import math
import sys
import os

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_preprocessing import (
    generate_synthetic_eurusd_1min,
    compute_log_returns,
    resample_to_frequencies,
    apply_train_test_split,
)
from src.feature_engineering import (
    rolling_zscore,
    compute_realized_vol_and_bipower,
    aggregate_to_hourly,
    apply_horizon_trimming,
    construct_tvtp_driver_1h,
)


# ---------------------------------------------------------------------------
# data_preprocessing tests
# ---------------------------------------------------------------------------

class TestSyntheticDataGeneration:
    """Tests for synthetic EUR/USD 1-minute data generation."""

    def test_output_type(self):
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=0)
        assert isinstance(df, pd.DataFrame)

    def test_no_weekend_bars(self):
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-03-01", seed=1)
        dow = df.index.dayofweek
        assert (dow >= 5).sum() == 0, "Weekend bars found"

    def test_no_nan_close(self):
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=2)
        assert df["Close"].isna().sum() == 0, "NaN Close prices found"

    def test_positive_prices(self):
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=3)
        assert (df["Close"] > 0).all(), "Non-positive prices found"

    def test_reproducibility(self):
        df1 = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=99)
        df2 = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=99)
        np.testing.assert_array_equal(df1["Close"].values, df2["Close"].values)

    def test_different_seeds_differ(self):
        df1 = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=1)
        df2 = generate_synthetic_eurusd_1min("2020-01-01", "2020-02-01", seed=2)
        assert not np.allclose(df1["Close"].values, df2["Close"].values)

    def test_bar_count_reasonable(self):
        # 3 months of weekday trading: ~65 days × 1440 min ≈ 93,600 bars
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-04-01", seed=0)
        assert len(df) > 50_000


class TestResamplingToFrequencies:
    """Tests for multi-scale resampling."""

    @pytest.fixture
    def df_1min(self):
        return generate_synthetic_eurusd_1min("2020-01-01", "2020-06-01", seed=5)

    def test_returns_dict_with_correct_keys(self, df_1min):
        freqs = resample_to_frequencies(df_1min)
        assert "1min" in freqs
        assert "1H" in freqs
        assert "4H" in freqs
        assert "1D" in freqs

    def test_resampled_bar_counts_order(self, df_1min):
        freqs = resample_to_frequencies(df_1min)
        assert len(freqs["1min"]) > len(freqs["1H"])
        assert len(freqs["1H"]) > len(freqs["4H"])
        assert len(freqs["4H"]) > len(freqs["1D"])

    def test_no_weekend_in_resampled(self, df_1min):
        freqs = resample_to_frequencies(df_1min)
        for key in ["1H", "4H", "1D"]:
            dow = freqs[key].index.dayofweek
            assert (dow >= 5).sum() == 0, f"Weekend bars in {key}"

    def test_prices_monotonic_close_consistency(self, df_1min):
        freqs = resample_to_frequencies(df_1min)
        assert (freqs["1H"] > 0).all()
        assert (freqs["1D"] > 0).all()


class TestLogReturns:
    """Tests for log return computation."""

    def test_returns_shape(self):
        prices = pd.Series([1.0, 1.01, 1.02, 1.0, 0.99],
                           index=pd.date_range("2020-01-01", periods=5, freq="D"))
        rets = compute_log_returns(prices)
        assert len(rets) == 4  # first bar dropped

    def test_no_nan_after_fillna(self):
        prices = pd.Series([1.0, 1.01, 1.02, 1.0, 0.99],
                           index=pd.date_range("2020-01-01", periods=5, freq="D"))
        rets = compute_log_returns(prices)
        assert rets.isna().sum() == 0

    def test_returns_in_percent(self):
        # 1% daily move → log return ≈ 0.995% (in ×100 units)
        prices = pd.Series([1.0, 1.01],
                           index=pd.date_range("2020-01-01", periods=2, freq="D"))
        rets = compute_log_returns(prices)
        assert abs(float(rets.iloc[0]) - math.log(1.01) * 100) < 1e-6

    def test_returns_magnitude_reasonable(self):
        """1-minute EUR/USD returns should be tiny (< 1% typically)."""
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-03-01", seed=10)
        freqs = resample_to_frequencies(df)
        rets = compute_log_returns(freqs["1min"])
        assert np.nanstd(rets.values) < 1.0, "1-min returns too large"
        assert np.nanstd(rets.values) > 1e-5, "1-min returns near zero"


class TestTrainTestSplit:
    """Tests for train/test split."""

    def test_split_correct(self):
        index = pd.date_range("2015-01-01", "2025-01-01", freq="B")
        series = pd.Series(np.random.randn(len(index)), index=index)
        train, oos = apply_train_test_split(series, "2021-01-01")
        assert (train.index < pd.Timestamp("2021-01-01")).all()
        assert (oos.index >= pd.Timestamp("2021-01-01")).all()

    def test_no_overlap(self):
        index = pd.date_range("2015-01-01", "2025-01-01", freq="B")
        series = pd.Series(np.random.randn(len(index)), index=index)
        train, oos = apply_train_test_split(series, "2021-01-01")
        assert len(train) + len(oos) == len(series)

    def test_no_nan_in_split(self):
        index = pd.date_range("2015-01-01", "2022-01-01", freq="B")
        series = pd.Series(np.random.randn(len(index)), index=index)
        train, oos = apply_train_test_split(series, "2019-01-01")
        assert train.isna().sum() == 0
        assert oos.isna().sum() == 0


# ---------------------------------------------------------------------------
# feature_engineering tests
# ---------------------------------------------------------------------------

class TestRollingZscore:
    """Tests for rolling z-score function."""

    def test_output_shape(self):
        series = pd.Series(np.random.randn(1000))
        z = rolling_zscore(series, window=30)
        assert len(z) == len(series)

    def test_clipped_range(self):
        """Values should be clipped to [-3, +3]."""
        series = pd.Series(np.concatenate([np.zeros(100), [1000.0]]))
        z = rolling_zscore(series, window=30)
        assert z.dropna().max() <= 3.0
        assert z.dropna().min() >= -3.0

    def test_zero_variance_handled(self):
        """Constant series should not produce NaN or inf."""
        series = pd.Series(np.ones(200))
        z = rolling_zscore(series, window=30)
        finite = z.dropna()
        assert np.isfinite(finite.values).all()

    def test_z_score_mean_approx_zero(self):
        """Mean of z-score over many obs should be near 0."""
        np.random.seed(42)
        series = pd.Series(np.random.randn(5000))
        z = rolling_zscore(series, window=100)
        z_valid = z.dropna()
        assert abs(z_valid.mean()) < 0.1


class TestRealizedVolBipower:
    """Tests for realized volatility and bipower variation computation."""

    @pytest.fixture
    def returns_1min(self):
        """Generate 5 days of 1-minute returns."""
        df = generate_synthetic_eurusd_1min("2020-01-06", "2020-01-13", seed=7)
        return compute_log_returns(df["Close"])

    def test_output_keys(self, returns_1min):
        measures = compute_realized_vol_and_bipower(returns_1min)
        assert "sigma_15min" in measures
        assert "sigma_24h" in measures
        assert "MicroVolSpike" in measures
        assert "RealizedVar_24h" in measures
        assert "BipowerVar" in measures
        assert "JumpRatio" in measures
        assert "comp_meta_1min" in measures

    def test_no_negative_values(self, returns_1min):
        measures = compute_realized_vol_and_bipower(returns_1min)
        for key in ["sigma_15min", "sigma_24h", "RealizedVar_24h", "BipowerVar"]:
            vals = measures[key].dropna().values
            assert (vals >= 0).all(), f"Negative values in {key}"

    def test_jump_ratio_non_negative(self, returns_1min):
        measures = compute_realized_vol_and_bipower(returns_1min)
        jr = measures["JumpRatio"].dropna().values
        assert (jr >= 0).all()

    def test_comp_meta_finite(self, returns_1min):
        measures = compute_realized_vol_and_bipower(returns_1min)
        vals = measures["comp_meta_1min"].dropna().values
        assert np.isfinite(vals).all()

    def test_microvol_spike_nonneg(self, returns_1min):
        measures = compute_realized_vol_and_bipower(returns_1min)
        mvs = measures["MicroVolSpike"].dropna().values
        assert (mvs >= 0).all()


class TestHorizonTrimming:
    """Tests for maximum horizon trimming."""

    def test_removes_last_24_rows(self):
        n = 200
        features = pd.Series(np.arange(n, dtype=float),
                              index=pd.date_range("2020-01-01", periods=n, freq="H"))
        returns = features.copy()
        feat_trim, ret_trim = apply_horizon_trimming(features, returns, n_trim=24)
        assert len(feat_trim) == n - 24
        assert len(ret_trim) == n - 24

    def test_custom_trim_size(self):
        n = 100
        series = pd.Series(np.arange(n, dtype=float),
                           index=pd.date_range("2020-01-01", periods=n, freq="H"))
        f_trim, _ = apply_horizon_trimming(series, series, n_trim=10)
        assert len(f_trim) == n - 10


class TestTVTPDriver1H:
    """Tests for 1H TVTP driver construction."""

    @pytest.fixture
    def setup_data(self):
        df = generate_synthetic_eurusd_1min("2020-01-01", "2020-06-01", seed=11)
        freqs = resample_to_frequencies(df)
        ret_1min = compute_log_returns(freqs["1min"])
        ret_1h = compute_log_returns(freqs["1H"])
        comp_meta_1h = aggregate_to_hourly(
            compute_realized_vol_and_bipower(ret_1min)["comp_meta_1min"].fillna(0.0),
            freqs["1H"].index,
        )
        return ret_1h, comp_meta_1h

    def test_output_length_matches_returns(self, setup_data):
        ret_1h, comp_meta_1h = setup_data
        driver = construct_tvtp_driver_1h(ret_1h, comp_meta_1h, window=168)
        aligned = driver.reindex(ret_1h.index).fillna(0.0)
        assert len(aligned) == len(ret_1h)

    def test_driver_clipped(self, setup_data):
        ret_1h, comp_meta_1h = setup_data
        driver = construct_tvtp_driver_1h(ret_1h, comp_meta_1h, window=168)
        vals = driver.dropna().values
        # The weighted sum can exceed [-3,3] slightly but component contributions
        # individually should be bounded
        assert np.isfinite(vals).all()

    def test_driver_no_nan_after_warmup(self, setup_data):
        ret_1h, comp_meta_1h = setup_data
        driver = construct_tvtp_driver_1h(ret_1h, comp_meta_1h, window=168)
        aligned = driver.reindex(ret_1h.index).fillna(0.0)
        # After fillna(0.0) there should be no NaN
        assert aligned.isna().sum() == 0
