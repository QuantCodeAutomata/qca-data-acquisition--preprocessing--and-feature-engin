"""
exp_1: Data Acquisition, Preprocessing, and Feature Engineering Pipeline.

Generates synthetic EUR/USD 1-minute data, resamples to multi-scale frequencies,
computes log returns, realized vol/bipower variation, composite stress drivers,
and TVTP driver vectors for 1H and 4H models.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_preprocessing import (
    generate_synthetic_eurusd_1min,
    compute_log_returns,
    resample_to_frequencies,
    apply_train_test_split,
    print_return_summary,
)
from src.feature_engineering import (
    compute_realized_vol_and_bipower,
    aggregate_to_hourly,
    rolling_zscore,
    construct_tvtp_driver_1h,
    compute_meso_vol_4h,
    download_auxiliary_data,
    construct_tvtp_driver_4h,
    apply_horizon_trimming,
)
from src.utils import save_json, validate_no_nan


def run_pipeline(
    start_date: str = "2015-01-01",
    end_date: str = "2025-01-01",
    split_date: str = "2021-01-01",
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run the full data pipeline and return all processed series.

    Parameters
    ----------
    start_date : str
    end_date   : str
    split_date : str  train/test boundary
    seed       : int  random seed for synthetic data
    verbose    : bool

    Returns
    -------
    dict  containing all return series, TVTP drivers, and metadata
    """
    t0 = time.time()

    # ------------------------------------------------------------------
    # STEP 0-1: Generate 1-minute data and resample
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_1] Generating synthetic EUR/USD 1-minute data …")

    df_1min = generate_synthetic_eurusd_1min(start_date, end_date, seed=seed)

    if verbose:
        print(f"  1-min bars: {len(df_1min):,}  "
              f"({df_1min.index.min().date()} – {df_1min.index.max().date()})")

    freqs = resample_to_frequencies(df_1min)

    prices = freqs  # dict: '1min', '1H', '4H', '1D'

    if verbose:
        for k, v in prices.items():
            if k != "1min":
                print(f"  {k} bars: {len(v):,}")

    # ------------------------------------------------------------------
    # STEP 2: Log returns at all frequencies
    # ------------------------------------------------------------------
    ret_1min = compute_log_returns(prices["1min"])
    ret_1h = compute_log_returns(prices["1H"])
    ret_4h = compute_log_returns(prices["4H"])
    ret_1d = compute_log_returns(prices["1D"])

    # Train/test split
    ret_1h_train, ret_1h_oos = apply_train_test_split(ret_1h, split_date)
    ret_4h_train, ret_4h_oos = apply_train_test_split(ret_4h, split_date)
    ret_1d_train, ret_1d_oos = apply_train_test_split(ret_1d, split_date)

    if verbose:
        print("\n[exp_1] Return series summary:")
        print_return_summary(ret_1d_train, "1D train")
        print_return_summary(ret_1d_oos, "1D OOS")
        print_return_summary(ret_4h_train, "4H train")
        print_return_summary(ret_4h_oos, "4H OOS")
        print_return_summary(ret_1h_train, "1H train")
        print_return_summary(ret_1h_oos, "1H OOS")

    # ------------------------------------------------------------------
    # STEP 3: Realized vol and bipower variation from 1-minute data
    # ------------------------------------------------------------------
    if verbose:
        print("\n[exp_1] Computing realized vol and bipower variation …")

    vol_measures = compute_realized_vol_and_bipower(ret_1min)

    # Aggregate composite signal to hourly
    index_1h = prices["1H"].index
    index_4h = prices["4H"].index

    comp_meta_1h = aggregate_to_hourly(
        vol_measures["comp_meta_1min"].fillna(0.0),
        index_1h,
    )

    # ------------------------------------------------------------------
    # STEP 4: 1H TVTP driver
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_1] Constructing 1H TVTP driver …")

    driver_1h = construct_tvtp_driver_1h(
        returns_1h=ret_1h,
        comp_meta_1h_raw=comp_meta_1h,
        window=720,
    )
    driver_1h = driver_1h.reindex(ret_1h.index).fillna(0.0)

    driver_1h_train, driver_1h_oos = apply_train_test_split(driver_1h, split_date)

    # ------------------------------------------------------------------
    # STEP 5: 4H TVTP driver
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_1] Constructing 4H TVTP driver (meso vol + macro) …")

    # Compute meso-scale composite signal at 4H timestamps
    comp_meta_4h = compute_meso_vol_4h(ret_1min, index_4h)

    # Download auxiliary data (VIX, US10Y)
    try:
        vix, us10y = download_auxiliary_data(start_date, end_date)
        if verbose:
            print(f"  VIX bars: {len(vix)}, US10Y bars: {len(us10y)}")
    except Exception as e:
        if verbose:
            print(f"  WARNING: auxiliary data download failed ({e}). Using zeros.")
        full_idx = pd.date_range(start_date, end_date, freq="B")
        vix = pd.Series(20.0, index=full_idx)     # placeholder VIX = 20
        us10y = pd.Series(2.0, index=full_idx)    # placeholder yield = 2%

    driver_4h = construct_tvtp_driver_4h(
        comp_meta_4h=comp_meta_4h,
        vix_series=vix,
        us10y_series=us10y,
        index_4h=index_4h,
        returns_4h=ret_4h,
        window=180,
    )
    driver_4h = driver_4h.reindex(ret_4h.index).fillna(0.0)

    driver_4h_train, driver_4h_oos = apply_train_test_split(driver_4h, split_date)

    # ------------------------------------------------------------------
    # STEP 6: Maximum horizon trimming (remove last 24 training rows)
    # ------------------------------------------------------------------
    ret_1h_train_trim, driver_1h_train_trim = apply_horizon_trimming(
        ret_1h_train, driver_1h_train
    )
    ret_4h_train_trim, driver_4h_train_trim = apply_horizon_trimming(
        ret_4h_train, driver_4h_train
    )
    ret_1d_train_trim, _ = apply_horizon_trimming(ret_1d_train, ret_1d_train)

    # ------------------------------------------------------------------
    # STEP 7: Validation
    # ------------------------------------------------------------------
    if verbose:
        print("\n[exp_1] Dataset size validation:")
        print(f"  1D  train: {len(ret_1d_train_trim):,} (target ≈ 1,871)")
        print(f"  1D  OOS  : {len(ret_1d_oos):,}   (target ≈ 1,562)")
        print(f"  4H  train: {len(ret_4h_train_trim):,} (target ≈ 9,654)")
        print(f"  4H  OOS  : {len(ret_4h_oos):,}   (target ≈ 8,055)")
        print(f"  1H  train: {len(ret_1h_train_trim):,} (target ≈ 37,345)")
        print(f"  1H  OOS  : {len(ret_1h_oos):,}  (target ≈ 31,152)")

        print("\n[exp_1] NaN validation:")
        for name, arr in [
            ("ret_1h_train", ret_1h_train_trim),
            ("ret_1h_oos", ret_1h_oos),
            ("ret_4h_train", ret_4h_train_trim),
            ("driver_1h_train", driver_1h_train_trim),
            ("driver_4h_train", driver_4h_train_trim),
        ]:
            n_nan = arr.isna().sum()
            status = "✓" if n_nan == 0 else f"✗ {n_nan} NaN"
            print(f"  {name}: {status}")

    # ------------------------------------------------------------------
    # Save processed data to parquet
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)

    ret_1h.to_parquet("data/returns_1h.parquet")
    ret_4h.to_parquet("data/returns_4h.parquet")
    ret_1d.to_parquet("data/returns_1d.parquet")
    ret_1min.to_parquet("data/returns_1min.parquet")
    driver_1h.to_parquet("data/tvtp_driver_1h.parquet")
    driver_4h.to_parquet("data/tvtp_driver_4h.parquet")

    # Also save auxiliary data for later experiments
    vix.to_parquet("data/vix.parquet")
    us10y.to_parquet("data/us10y.parquet")

    # Save vol measures comp_meta at 1h
    comp_meta_1h.to_parquet("data/comp_meta_1h.parquet")
    comp_meta_4h.to_parquet("data/comp_meta_4h.parquet")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_1] Pipeline complete in {elapsed:.1f}s")

    return {
        "ret_1min": ret_1min,
        "ret_1h": ret_1h,
        "ret_4h": ret_4h,
        "ret_1d": ret_1d,
        "ret_1h_train": ret_1h_train_trim,
        "ret_1h_oos": ret_1h_oos,
        "ret_4h_train": ret_4h_train_trim,
        "ret_4h_oos": ret_4h_oos,
        "ret_1d_train": ret_1d_train_trim,
        "ret_1d_oos": ret_1d_oos,
        "driver_1h": driver_1h,
        "driver_4h": driver_4h,
        "driver_1h_train": driver_1h_train_trim,
        "driver_4h_train": driver_4h_train_trim,
        "driver_1h_oos": driver_1h_oos,
        "driver_4h_oos": driver_4h_oos,
        "vix": vix,
        "us10y": us10y,
        "comp_meta_1h": comp_meta_1h,
        "comp_meta_4h": comp_meta_4h,
    }


if __name__ == "__main__":
    pipeline_data = run_pipeline(verbose=True)
    print("\n[exp_1] Done.")
