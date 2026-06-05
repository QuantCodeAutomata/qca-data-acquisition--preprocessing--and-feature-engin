"""
exp_5: GARCH(1,1) Benchmark Estimation and Diebold-Mariano Test (H1).

Estimates GARCH(1,1) on hourly returns, generates OOS forecasts,
and runs the DM test against the MS-GARCH volatility forecast.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.garch_benchmark import (
    estimate_garch11,
    forecast_garch11,
    apply_ewma_smoothing,
    diebold_mariano_test,
    compute_rmse,
    compute_spearman_ic as compute_spearman_ic_garch,
)
from src.utils import save_json


def run_dm_test(
    ret_1h_train: np.ndarray,
    ret_1h_oos: np.ndarray,
    sigma_smooth_MS: np.ndarray,
    RV_smooth: np.ndarray,
    verbose: bool = True,
) -> dict:
    """
    Estimate GARCH(1,1) and run Diebold-Mariano test.

    Parameters
    ----------
    ret_1h_train     : np.ndarray  training returns
    ret_1h_oos       : np.ndarray  OOS returns
    sigma_smooth_MS  : np.ndarray  EWMA-smoothed MS-GARCH vol forecast (from exp_4)
    RV_smooth        : np.ndarray  EWMA-smoothed realised volatility proxy
    verbose          : bool

    Returns
    -------
    dict
    """
    t0 = time.time()

    # ------------------------------------------------------------------
    # GARCH(1,1) estimation
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_5] Estimating GARCH(1,1) on {len(ret_1h_train)} hourly bars …")

    garch_params = estimate_garch11(ret_1h_train)

    if verbose:
        print(f"  ω={garch_params['omega']:.6f}  α={garch_params['alpha']:.4f}  "
              f"β={garch_params['beta']:.4f}  persistence={garch_params['persistence']:.4f}")
        print(f"  (target: ω≈0.001680, α≈0.3038, β≈0.6076, persistence≈0.9114)")

    # ------------------------------------------------------------------
    # OOS forecasts
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_5] Generating {len(ret_1h_oos)} OOS GARCH(1,1) forecasts …")

    sigma_hat_GARCH = forecast_garch11(garch_params, ret_1h_train, ret_1h_oos)
    sigma_smooth_GARCH = apply_ewma_smoothing(sigma_hat_GARCH, span=24)

    # ------------------------------------------------------------------
    # Align lengths (ensure all three series match)
    # ------------------------------------------------------------------
    T = min(len(sigma_smooth_MS), len(sigma_smooth_GARCH), len(RV_smooth))
    sigma_smooth_MS = sigma_smooth_MS[:T]
    sigma_smooth_GARCH = sigma_smooth_GARCH[:T]
    RV_smooth = RV_smooth[:T]

    # ------------------------------------------------------------------
    # DM test
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_5] Running Diebold-Mariano test …")

    dm_result = diebold_mariano_test(sigma_smooth_MS, sigma_smooth_GARCH, RV_smooth)

    if verbose:
        print(f"  DM stat: {dm_result['DM_stat']:.4f}  (target +4.7040)")
        print(f"  p-value: {dm_result['p_value']:.2e}   (target 1.28e-6)")
        print(f"  d̄ = {dm_result['d_bar']:.6f}")

    # ------------------------------------------------------------------
    # Additional metrics
    # ------------------------------------------------------------------
    rmse_ms = compute_rmse(sigma_smooth_MS, RV_smooth)
    rmse_garch = compute_rmse(sigma_smooth_GARCH, RV_smooth)

    ic_ms = compute_spearman_ic_garch(sigma_smooth_MS, RV_smooth)
    ic_garch = compute_spearman_ic_garch(sigma_smooth_GARCH, RV_smooth)

    me_ms = float(np.mean(sigma_smooth_MS - RV_smooth))
    me_garch = float(np.mean(sigma_smooth_GARCH - RV_smooth))

    if verbose:
        print(f"\n[exp_5] Comparison metrics:")
        print(f"  RMSE:  MS={rmse_ms:.6f}  GARCH={rmse_garch:.6f}  "
              f"(targets: 0.036711, 0.037411)")
        print(f"  Spearman IC: MS={ic_ms:.4f}  GARCH={ic_garch:.4f}  "
              f"(targets: 0.5371, 0.5264)")
        print(f"  Mean error: MS={me_ms:.6f}  GARCH={me_garch:.6f}  "
              f"(targets: 0.001256, 0.002324)")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    np.save("data/sigma_smooth_GARCH_oos.npy", sigma_smooth_GARCH)

    results = {
        "garch_params": garch_params,
        "DM_stat": dm_result["DM_stat"],
        "p_value": dm_result["p_value"],
        "d_bar": dm_result["d_bar"],
        "SE_d": dm_result["SE_d"],
        "bandwidth": dm_result["bandwidth"],
        "RMSE_MS": float(rmse_ms),
        "RMSE_GARCH": float(rmse_garch),
        "IC_MS": float(ic_ms),
        "IC_GARCH": float(ic_garch),
        "ME_MS": float(me_ms),
        "ME_GARCH": float(me_garch),
    }
    save_json(results, "results/dm_test_results.json")
    save_json(garch_params, "results/params_garch11.json")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_5] Complete in {elapsed:.1f}s")
        if dm_result["DM_stat"] > 0:
            print("  ✓ H1 supported: MS-GARCH outperforms GARCH(1,1) (DM > 0)")
        else:
            print("  ✗ H1 not supported with this data")

    return results


if __name__ == "__main__":
    ret_1h = pd.read_parquet("data/returns_1h.parquet")
    split = pd.Timestamp("2021-01-01")
    ret_1h_train = ret_1h[ret_1h.index < split].values.astype(np.float64)
    ret_1h_oos = ret_1h[ret_1h.index >= split].values.astype(np.float64)

    sigma_smooth_MS = np.load("data/sigma_smooth_MS_oos.npy")
    RV_smooth = np.load("data/RV_smooth_oos.npy")

    run_dm_test(ret_1h_train, ret_1h_oos, sigma_smooth_MS, RV_smooth, verbose=True)
