"""
Data Acquisition and Preprocessing Pipeline for EUR/USD MS-GARCH project.
Implements exp_1 steps 0-2: data generation, resampling, return computation.
"""

import numpy as np
import pandas as pd
import warnings
from typing import Dict, Tuple, Optional

import yfinance as yf


def generate_synthetic_eurusd_1min(
    start_date: str = "2015-01-01",
    end_date: str = "2025-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic synthetic EUR/USD 1-minute OHLCV data.

    Uses a GARCH(1,1)-driven price path with session-based volatility
    multipliers and weekend exclusion.

    Parameters
    ----------
    start_date : str  ISO date string
    end_date   : str  ISO date string
    seed       : int  Random seed for reproducibility

    Returns
    -------
    pd.DataFrame  with DatetimeIndex (UTC, minute freq) and columns
                  [Open, High, Low, Close, Volume]
    """
    rng = np.random.default_rng(seed)

    # Build 1-minute trading calendar (exclude Sat=5, Sun=6)
    minutes = pd.date_range(start=start_date, end=end_date, freq="min", tz="UTC")
    minutes = minutes[minutes.dayofweek < 5]

    T = len(minutes)

    # GARCH(1,1) parameters (per-minute squared returns)
    base_annual_vol = 0.08          # 8 % annualised
    per_min_var_base = (base_annual_vol / 100) ** 2 / (252 * 1440)
    omega = per_min_var_base * (1 - 0.08 - 0.91)
    alpha_g = 0.08
    beta_g = 0.91

    # Session multipliers (UTC hours)
    hours = minutes.hour
    session_mult = np.ones(T, dtype=np.float64)
    # Tokyo overlap 22-07 UTC: 0.7
    session_mult[(hours >= 22) | (hours < 7)] = 0.7
    # London 07-16 UTC: 1.3
    session_mult[(hours >= 7) & (hours < 12)] = 1.3
    # NY 12-21 UTC: 1.2
    session_mult[(hours >= 12) & (hours < 16)] = 1.5  # London-NY overlap
    session_mult[(hours >= 16) & (hours < 21)] = 1.2

    # Simulate GARCH variance
    # Use pure Gaussian innovation (without session multiplier) in the GARCH
    # update to guarantee stationarity: E[h_{t+1}] = omega + (alpha+beta)*h_t.
    # Session multiplier is applied only to the output return, not fed back.
    h = np.empty(T, dtype=np.float64)
    h[0] = omega / max(1.0 - alpha_g - beta_g, 1e-8)

    z = rng.standard_normal(T)
    returns_pct = np.empty(T, dtype=np.float64)

    for t in range(T):
        sigma_t = np.sqrt(max(h[t], 1e-20))
        returns_pct[t] = sigma_t * session_mult[t] * z[t] * 100
        if t + 1 < T:
            # GARCH update uses the pure (un-scaled) innovation z[t]*sigma_t
            pure_innov_sq = (z[t] * sigma_t) ** 2
            h[t + 1] = omega + alpha_g * pure_innov_sq + beta_g * h[t]
            h[t + 1] = max(h[t + 1], 1e-20)

    # Clip extreme per-minute returns to ±5 % to prevent price blow-up
    returns_pct = np.clip(returns_pct, -5.0, 5.0)

    # Build price series
    start_price = 1.10
    log_prices = np.cumsum(np.log1p(returns_pct / 100))
    prices = start_price * np.exp(log_prices)

    # Clip to plausible EUR/USD range
    prices = np.clip(prices, 0.80, 1.50)

    # Create OHLCV  (use rng.random for element-wise random uniform scaling)
    spread = prices * 0.00005  # 5-pip spread
    df = pd.DataFrame(
        {
            "Open": prices,
            "High": prices + rng.random(T) * spread,
            "Low": prices - rng.random(T) * spread,
            "Close": prices,
            "Volume": rng.integers(100, 5000, size=T).astype(float),
        },
        index=minutes,
    )
    # Ensure OHLC consistency
    df["High"] = df[["Open", "High", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)

    return df


def load_eurusd_daily_yfinance(
    start_date: str = "2015-01-01",
    end_date: str = "2025-01-01",
) -> pd.Series:
    """
    Download EUR/USD daily close prices from yfinance.

    Parameters
    ----------
    start_date : str
    end_date   : str

    Returns
    -------
    pd.Series  of close prices with DatetimeIndex (weekdays only)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            "EURUSD=X",
            start=start_date,
            end=end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )

    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].iloc[:, 0]
    else:
        close = raw["Close"]

    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)

    # Remove weekends
    close = close[close.index.dayofweek < 5]

    # Forward-fill small gaps (up to 3 days)
    close = close.reindex(
        pd.date_range(close.index.min(), close.index.max(), freq="D")
    ).ffill(limit=3)
    close = close[close.index.dayofweek < 5].dropna()

    return close


def resample_to_frequencies(
    df_1min: pd.DataFrame,
) -> Dict[str, pd.Series]:
    """
    Resample 1-minute close prices to 1H, 4H, and 1D frequencies.

    Uses strictly causal last-close aggregation (closed='right', label='right').
    Weekend bars are removed from all outputs.

    Parameters
    ----------
    df_1min : pd.DataFrame  with DatetimeIndex and 'Close' column

    Returns
    -------
    dict  keys: '1min', '1H', '4H', '1D', values: pd.Series of close prices
    """
    assert "Close" in df_1min.columns, "DataFrame must have 'Close' column"
    close_1min = df_1min["Close"].dropna()

    def _remove_weekends(s: pd.Series) -> pd.Series:
        return s[s.index.dayofweek < 5]

    df_1h = _remove_weekends(
        close_1min.resample("1h", closed="right", label="right").last().dropna()
    )
    df_4h = _remove_weekends(
        close_1min.resample("4h", closed="right", label="right").last().dropna()
    )
    df_1d = _remove_weekends(
        close_1min.resample("1D", closed="right", label="right").last().dropna()
    )

    return {
        "1min": _remove_weekends(close_1min),
        "1H": df_1h,
        "4H": df_4h,
        "1D": df_1d,
    }


def compute_log_returns(price_series: pd.Series) -> pd.Series:
    """
    Compute percentage log returns: r_t = log(P_t / P_{t-1}) * 100.

    First NaN is dropped; remaining NaN replaced with 0.

    Parameters
    ----------
    price_series : pd.Series  of prices

    Returns
    -------
    pd.Series  of percentage log returns
    """
    assert len(price_series) > 1, "Need at least 2 prices"
    returns = np.log(price_series / price_series.shift(1)) * 100
    returns = returns.iloc[1:]  # drop first NaN
    returns = returns.fillna(0.0)
    return returns


def apply_train_test_split(
    series: pd.Series,
    split_date: str = "2021-01-01",
) -> Tuple[pd.Series, pd.Series]:
    """
    Split time series at split_date.

    Parameters
    ----------
    series     : pd.Series  with DatetimeIndex
    split_date : str  ISO date string

    Returns
    -------
    (train_series, test_series)
    """
    split_ts = pd.Timestamp(split_date)
    train = series[series.index < split_ts]
    test = series[series.index >= split_ts]
    return train, test


def forward_fill_auxiliary_to_index(
    aux_daily: pd.Series,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    Forward-fill a daily auxiliary series (VIX, yields) to a finer-frequency index.

    Parameters
    ----------
    aux_daily    : pd.Series  daily series
    target_index : pd.DatetimeIndex  target (higher-frequency) index

    Returns
    -------
    pd.Series  aligned and forward-filled to target_index
    """
    # Ensure tz-naive
    aux_tz = aux_daily.copy()
    if aux_tz.index.tz is not None:
        aux_tz.index = aux_tz.index.tz_localize(None)
    tgt = target_index
    if tgt.tz is not None:
        tgt = tgt.tz_localize(None)

    combined = aux_tz.reindex(tgt.union(aux_tz.index)).ffill()
    return combined.reindex(tgt)


def print_return_summary(returns: pd.Series, label: str = "") -> None:
    """Print summary statistics for a return series."""
    from scipy.stats import skew, kurtosis as kurt

    r = returns.values
    print(
        f"[{label}] n={len(r):,} mean={r.mean():.6f} "
        f"std={r.std():.4f} min={r.min():.4f} max={r.max():.4f} "
        f"skew={skew(r):.3f} kurt={kurt(r):.3f} nan={np.isnan(r).sum()}"
    )
