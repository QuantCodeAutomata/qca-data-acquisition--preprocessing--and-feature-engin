"""
Feature Engineering Pipeline for EUR/USD MS-GARCH project.
Implements exp_1 steps 3-6: realized vol, bipower variation,
composite stress drivers, and TVTP driver vectors.
"""

import numpy as np
import pandas as pd
import warnings
from typing import Tuple, Optional

import yfinance as yf


# ---------------------------------------------------------------------------
# Low-level vol / jump measures
# ---------------------------------------------------------------------------

def compute_realized_vol_and_bipower(
    returns_1min: pd.Series,
    window_short: int = 15,
    window_long: int = 1440,
) -> pd.DataFrame:
    """
    Compute realized volatility measures from 1-minute returns.

    Parameters
    ----------
    returns_1min : pd.Series  percentage log returns at 1-minute frequency
    window_short : int        short window for sigma_15min (default 15)
    window_long  : int        long window for sigma_24h / RealizedVar (default 1440)

    Returns
    -------
    pd.DataFrame  columns: [MicroVolSpike, RealizedVar_24h, BipowerVar,
                            JumpRatio, comp_meta_1min]
    """
    r = returns_1min.copy()

    # Rolling variance proxies
    r2 = r ** 2

    sigma_short = np.sqrt(r2.rolling(window_short, min_periods=window_short // 2).mean())
    sigma_long = np.sqrt(r2.rolling(window_long, min_periods=window_long // 2).mean())

    micro_vol_spike = sigma_short / sigma_long.clip(lower=1e-8)

    # Realized variance (sum of squared returns over 24h window)
    rv_24h = r2.rolling(window_long, min_periods=window_long // 2).sum()

    # Bipower variation: (pi/2) * (N/(N-1)) * sum(|r_{t-1}| * |r_t|)
    abs_r = r.abs()
    n = window_long
    bv_kernel = (np.pi / 2) * (n / (n - 1)) * (
        abs_r.shift(1) * abs_r
    ).rolling(n, min_periods=n // 2).sum()

    jump_ratio = rv_24h / bv_kernel.clip(lower=1e-8)

    comp_meta = micro_vol_spike * np.log1p(jump_ratio)

    df = pd.DataFrame(
        {
            "sigma_15min": sigma_short,
            "sigma_24h": sigma_long,
            "MicroVolSpike": micro_vol_spike,
            "RealizedVar_24h": rv_24h,
            "BipowerVar": bv_kernel,
            "JumpRatio": jump_ratio,
            "comp_meta_1min": comp_meta,
        }
    )
    return df


def aggregate_to_hourly(
    series_1min: pd.Series,
    index_1h: pd.DatetimeIndex,
) -> pd.Series:
    """
    Aggregate a 1-minute signal to hourly by taking the last value in each window.

    Parameters
    ----------
    series_1min : pd.Series  1-minute series
    index_1h    : pd.DatetimeIndex  target hourly index

    Returns
    -------
    pd.Series  reindexed to index_1h, forward-filled
    """
    hourly = series_1min.resample("1h", closed="right", label="right").last()
    # Remove weekends
    hourly = hourly[hourly.index.dayofweek < 5]
    hourly = hourly.reindex(index_1h).ffill()
    return hourly


def rolling_zscore(
    series: pd.Series,
    window: int,
    clip_val: float = 3.0,
) -> pd.Series:
    """
    Compute causal rolling z-score and clip to [-clip_val, +clip_val].

    Parameters
    ----------
    series   : pd.Series
    window   : int   rolling window
    clip_val : float  clip bound (default 3)

    Returns
    -------
    pd.Series
    """
    roll = series.rolling(window, min_periods=window // 2)
    z = (series - roll.mean()) / roll.std().clip(lower=1e-8)
    return z.clip(-clip_val, clip_val)


# ---------------------------------------------------------------------------
# Seasonality features
# ---------------------------------------------------------------------------

def _expanding_mean_by_group(
    series: pd.Series,
    group_labels: np.ndarray,
    n_groups: int,
) -> pd.Series:
    """
    For each element, compute the expanding mean of |series| among all
    prior elements in the same group.
    """
    abs_s = series.abs().values
    vals = np.full(len(series), np.nan)
    sums = np.zeros(n_groups, dtype=np.float64)
    counts = np.zeros(n_groups, dtype=np.int64)

    for i in range(len(series)):
        g = int(group_labels[i])
        if counts[g] > 0:
            vals[i] = sums[g] / counts[g]
        sums[g] += abs_s[i]
        counts[g] += 1

    return pd.Series(vals, index=series.index)


def compute_dow_seasonality(
    returns: pd.Series,
    freq_window: int,
) -> pd.Series:
    """
    Day-of-week seasonality: expanding causal mean of |r| by DOW,
    then rolling z-scored and lagged 1 period.

    Parameters
    ----------
    returns     : pd.Series  return series
    freq_window : int   z-score rolling window

    Returns
    -------
    pd.Series  (already shifted by 1 period)
    """
    dow = returns.index.dayofweek.values  # 0=Mon … 6=Sun
    expanding_mean = _expanding_mean_by_group(returns, dow, 7)
    z = rolling_zscore(expanding_mean, freq_window)
    return z.shift(1).fillna(0.0)


def compute_hour_seasonality(
    returns: pd.Series,
    freq_window: int,
) -> pd.Series:
    """
    Hour-of-day seasonality: expanding causal mean of |r| by hour,
    then rolling z-scored and lagged 1 period.

    Parameters
    ----------
    returns     : pd.Series  hourly return series
    freq_window : int   z-score rolling window

    Returns
    -------
    pd.Series  (already shifted by 1 period)
    """
    hour = returns.index.hour.values
    expanding_mean = _expanding_mean_by_group(returns, hour, 24)
    z = rolling_zscore(expanding_mean, freq_window)
    return z.shift(1).fillna(0.0)


# ---------------------------------------------------------------------------
# 1H TVTP driver
# ---------------------------------------------------------------------------

def construct_tvtp_driver_1h(
    returns_1h: pd.Series,
    comp_meta_1h_raw: pd.Series,
    window: int = 720,
) -> pd.Series:
    """
    Assemble the 1H composite TVTP driver vector.

    z_t^(1H) = 0.80 * comp_meta_1h_z[t-1]
             + 0.10 * DOW_Seasonality[t-1]
             + 0.10 * Hour_Seasonality[t-1]

    Parameters
    ----------
    returns_1h       : pd.Series  1H log returns
    comp_meta_1h_raw : pd.Series  raw composite signal (already at 1H index)
    window           : int        z-score window (720 = 30 days * 24 h)

    Returns
    -------
    pd.Series
    """
    z_comp = rolling_zscore(comp_meta_1h_raw, window).shift(1).fillna(0.0)
    dow_feat = compute_dow_seasonality(returns_1h, window)
    hour_feat = compute_hour_seasonality(returns_1h, window)

    driver = 0.80 * z_comp + 0.10 * dow_feat + 0.10 * hour_feat
    return driver.fillna(0.0)


# ---------------------------------------------------------------------------
# 4H meso-scale vol measures (computed at each 4H timestamp)
# ---------------------------------------------------------------------------

def compute_meso_vol_4h(
    returns_1min: pd.Series,
    index_4h: pd.DatetimeIndex,
    window_long: int = 7200,
    window_short: int = 60,
) -> pd.Series:
    """
    Compute the 4H composite meso-scale stress signal.

    Uses the trailing 7200-minute (120h) and 60-minute windows.

    Parameters
    ----------
    returns_1min : pd.Series  1-minute percentage log returns
    index_4h     : pd.DatetimeIndex  4H bar timestamps
    window_long  : int  long window in minutes (7200 = 120h)
    window_short : int  short window in minutes (60 = 1h)

    Returns
    -------
    pd.Series  comp_meta_4h indexed at index_4h
    """
    r = returns_1min.values.astype(np.float64)
    r2 = r ** 2
    n_long = window_long
    n_short = window_short

    # Pre-compute cumulative sum of squared returns for efficient windowing
    # We'll compute at 1-min frequency then resample
    abs_r = np.abs(r)

    n = len(r)
    rv_long = np.full(n, np.nan)
    rv_short = np.full(n, np.nan)
    bv_long = np.full(n, np.nan)

    for i in range(n_long, n):
        window_vals = r[i - n_long: i]
        rv_long[i] = np.sum(window_vals ** 2)
        sigma_long = np.sqrt(np.mean(window_vals ** 2))

        w_short = r[i - n_short: i]
        sigma_short = np.sqrt(np.mean(w_short ** 2))
        rv_short[i] = sigma_short

        # Bipower variation over 7200 obs
        av = np.abs(window_vals)
        bv_long[i] = (np.pi / 2) * (n_long / (n_long - 1)) * np.sum(av[:-1] * av[1:])

    rv_long = pd.Series(rv_long, index=returns_1min.index)
    rv_short_s = pd.Series(rv_short, index=returns_1min.index)
    bv_long_s = pd.Series(bv_long, index=returns_1min.index)

    # Sigma_120h and sigma_recent at 1-min
    sigma_120h_1min = np.sqrt(rv_long / n_long)
    meso_vol_spike_1min = rv_short_s / sigma_120h_1min.clip(lower=1e-8)
    jump_ratio_1min = rv_long / bv_long_s.clip(lower=1e-8)
    comp_meta_1min = meso_vol_spike_1min * np.log1p(jump_ratio_1min)

    # Aggregate to 4H by taking last value
    comp_4h = comp_meta_1min.resample("4h", closed="right", label="right").last()
    comp_4h = comp_4h[comp_4h.index.dayofweek < 5]
    comp_4h = comp_4h.reindex(index_4h).ffill()
    return comp_4h.fillna(0.0)


# ---------------------------------------------------------------------------
# Auxiliary data: VIX and US10Y
# ---------------------------------------------------------------------------

def download_auxiliary_data(
    start_date: str = "2015-01-01",
    end_date: str = "2025-01-01",
) -> Tuple[pd.Series, pd.Series]:
    """
    Download VIX and US 10-year Treasury yield daily data.

    VIX from yfinance '^VIX'; US10Y from yfinance '^TNX'.

    Parameters
    ----------
    start_date : str
    end_date   : str

    Returns
    -------
    (vix_series, us10y_series)  both pd.Series with DatetimeIndex
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # VIX
        vix_raw = yf.download(
            "^VIX", start=start_date, end=end_date,
            interval="1d", auto_adjust=True, progress=False,
        )
        if isinstance(vix_raw.columns, pd.MultiIndex):
            vix = vix_raw["Close"].iloc[:, 0]
        else:
            vix = vix_raw["Close"]
        vix.index = pd.to_datetime(vix.index).tz_localize(None)
        vix = vix.dropna()

        # US10Y (TNX is quoted in percent; multiply by 10 to get bps, or keep as %)
        tnx_raw = yf.download(
            "^TNX", start=start_date, end=end_date,
            interval="1d", auto_adjust=True, progress=False,
        )
        if isinstance(tnx_raw.columns, pd.MultiIndex):
            us10y = tnx_raw["Close"].iloc[:, 0]
        else:
            us10y = tnx_raw["Close"]
        us10y.index = pd.to_datetime(us10y.index).tz_localize(None)
        us10y = us10y.dropna()

    # Forward-fill to full weekday calendar
    full_idx = pd.date_range(start_date, end_date, freq="B")
    vix = vix.reindex(full_idx).ffill().bfill()
    us10y = us10y.reindex(full_idx).ffill().bfill()

    return vix, us10y


# ---------------------------------------------------------------------------
# 4H TVTP driver
# ---------------------------------------------------------------------------

def construct_tvtp_driver_4h(
    comp_meta_4h: pd.Series,
    vix_series: pd.Series,
    us10y_series: pd.Series,
    index_4h: pd.DatetimeIndex,
    returns_4h: pd.Series,
    window: int = 180,
) -> pd.Series:
    """
    Assemble the 4H composite TVTP driver vector.

    z_t^(4H) = 0.60 * comp_meta_4h_z[t-1]
             + 0.25 * DOW_Seasonality[t-1]
             + 0.15 * Macro_Stress_Index[t-1]

    Parameters
    ----------
    comp_meta_4h : pd.Series  raw 4H composite signal
    vix_series   : pd.Series  daily VIX
    us10y_series : pd.Series  daily US10Y yield
    index_4h     : pd.DatetimeIndex
    returns_4h   : pd.Series  4H log returns
    window       : int        z-score window (180 = 30 days * 6 bars/day)

    Returns
    -------
    pd.Series  TVTP driver at 4H frequency
    """
    from src.data_preprocessing import forward_fill_auxiliary_to_index

    # Align VIX and US10Y to 4H index
    vix_4h = forward_fill_auxiliary_to_index(vix_series, index_4h).ffill().fillna(0.0)
    yield_4h = forward_fill_auxiliary_to_index(us10y_series, index_4h).ffill().fillna(0.0)

    # Z-score each component and lag 1 period
    z_comp = rolling_zscore(comp_meta_4h.reindex(index_4h).ffill().fillna(0.0), window).shift(1).fillna(0.0)
    vix_z = rolling_zscore(vix_4h, window).shift(1).fillna(0.0)
    yield_z = rolling_zscore(yield_4h, window).shift(1).fillna(0.0)
    macro_stress = vix_z + yield_z

    # DOW seasonality
    dow_feat = compute_dow_seasonality(returns_4h, window)

    driver = 0.60 * z_comp + 0.25 * dow_feat + 0.15 * macro_stress
    return driver.fillna(0.0)


# ---------------------------------------------------------------------------
# Maximum horizon trimming
# ---------------------------------------------------------------------------

def apply_horizon_trimming(
    features: pd.Series,
    returns: pd.Series,
    n_trim: int = 24,
) -> Tuple[pd.Series, pd.Series]:
    """
    Remove the last n_trim rows from training features and returns.

    Parameters
    ----------
    features : pd.Series  feature series
    returns  : pd.Series  return series
    n_trim   : int        number of rows to remove from end

    Returns
    -------
    (trimmed_features, trimmed_returns)
    """
    return features.iloc[:-n_trim], returns.iloc[:-n_trim]
