"""
exp_4: 1H Micro-Scale AR(1)-MS-GARCH with TVTP.

Estimates the hourly MS-GARCH model, computes entropy filtering,
ACF absorption test, churn stability test, and probability-weighted
MS-GARCH vol forecast for the Diebold-Mariano test.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ms_garch import (
    warmup_jit,
    estimate_static_model,
    estimate_tvtp_model,
    sort_states_by_variance,
    run_oos_filter_tvtp,
    hamilton_filter_tvtp,
    hamilton_filter_static,
)
from src.diagnostics import (
    compute_rcm,
    compute_bss,
    compute_arch_lm,
    compute_ks_tests,
    compute_conditional_volatility,
    compute_shannon_entropy,
    compute_expected_dwell_times,
    acf_lag1,
    compute_acf_absorption,
)
from src.garch_benchmark import apply_ewma_smoothing
from src.utils import save_json, compute_annualisation_factor, compute_smoothed_ms_vol


def run_1h_model(
    ret_1h_train: np.ndarray,
    ret_1h_oos: np.ndarray,
    driver_1h_train: np.ndarray,
    driver_1h_oos: np.ndarray,
    ret_1min: pd.Series = None,
    index_1h_oos: pd.DatetimeIndex = None,
    n_restarts: int = 2,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Estimate and validate 1H TVTP MS-GARCH model.

    Parameters
    ----------
    ret_1h_train      : np.ndarray
    ret_1h_oos        : np.ndarray
    driver_1h_train   : np.ndarray  already lagged 1 period
    driver_1h_oos     : np.ndarray
    ret_1min          : pd.Series  optional, for hourly RV computation
    index_1h_oos      : pd.DatetimeIndex  optional
    n_restarts        : int
    seed              : int
    verbose           : bool

    Returns
    -------
    dict
    """
    t0 = time.time()
    warmup_jit()

    # ------------------------------------------------------------------
    # Static model
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_4] Estimating static 1H MS-GARCH ({len(ret_1h_train)} bars) …")

    static_result = estimate_static_model(
        ret_1h_train.astype(np.float64), n_restarts=n_restarts, seed=seed
    )
    loglik_static = static_result["loglik"]
    aic_static = static_result["AIC"]

    if verbose:
        print(f"  Static  log-lik: {loglik_static:.2f}  AIC: {aic_static:.2f}")

    # ------------------------------------------------------------------
    # TVTP model
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_4] Estimating TVTP 1H MS-GARCH …")

    tvtp_result = estimate_tvtp_model(
        ret_1h_train.astype(np.float64),
        driver_1h_train.astype(np.float64),
        theta_static_init=static_result["theta_best"],
        n_restarts=n_restarts,
        seed=seed,
    )
    loglik_tvtp = tvtp_result["loglik"]
    aic_tvtp = tvtp_result["AIC"]
    delta_aic = aic_static - aic_tvtp

    if verbose:
        print(f"  TVTP    log-lik: {loglik_tvtp:.2f}  AIC: {aic_tvtp:.2f}")
        print(f"  ΔAIC = {delta_aic:.1f}  (target +499.9)")

    use_tvtp = delta_aic > 0
    best_result = tvtp_result if use_tvtp else static_result
    gamma_matrix = tvtp_result["gamma_matrix"] if use_tvtp else np.zeros((3, 3))

    p_raw = best_result["decoded_params"]
    xi_train_raw = best_result["xi_filtered"]

    # State sorting
    p_sorted = sort_states_by_variance(p_raw, xi_train_raw, ret_1h_train)
    sort_idx = p_sorted.get("sort_idx", np.arange(3))
    gamma_sorted = gamma_matrix[np.ix_(sort_idx, sort_idx)]
    p = p_sorted

    # Re-run training filter
    if use_tvtp:
        ll_train, xi_train_s, sigma2_train_s = hamilton_filter_tvtp(
            ret_1h_train.astype(np.float64),
            p["A_matrix"].flatten().astype(np.float64),
            gamma_sorted.flatten().astype(np.float64),
            driver_1h_train.astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )
    else:
        ll_train, xi_train_s, sigma2_train_s = hamilton_filter_static(
            ret_1h_train.astype(np.float64),
            p["P"].flatten().astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )

    if verbose:
        dwell = compute_expected_dwell_times(p["P"])
        print(f"\n[exp_4] Dwell: Calm={dwell[0]:.1f}h, Turbulent={dwell[1]:.1f}h, Crisis={dwell[2]:.1f}h")

    # ------------------------------------------------------------------
    # OOS filter
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[exp_4] Running OOS filter ({len(ret_1h_oos)} bars) …")

    last_sigma2 = sigma2_train_s[-1]
    last_xi = xi_train_s[-1]

    _, xi_oos, sigma2_oos = run_oos_filter_tvtp(
        ret_1h_oos.astype(np.float64),
        driver_1h_oos.astype(np.float64),
        p,
        gamma_sorted,
        last_sigma2,
        last_xi,
    )

    state_oos = np.argmax(xi_oos, axis=1)
    H, H_tilde = compute_shannon_entropy(xi_oos)

    # ------------------------------------------------------------------
    # Phase B: Shannon entropy filter
    # ------------------------------------------------------------------
    entropy_threshold = 0.85
    active_mask = H_tilde <= entropy_threshold
    n_active = int(active_mask.sum())
    if verbose:
        print(f"\n[exp_4] Entropy filter: {n_active:,} active bars "
              f"({100*n_active/len(H_tilde):.1f}% of OOS)")

    # ------------------------------------------------------------------
    # Phase C: ACF absorption
    # ------------------------------------------------------------------
    acf_abs = compute_acf_absorption(ret_1h_oos, state_oos, p["mu"], p["phi"], sigma2_oos)
    if verbose:
        print(f"\n[exp_4] ACF absorption:")
        print(f"  Unconditional ACF(r^2) lag-1: {acf_abs['acf_uncond']:.4f} (target 0.2579)")
        print(f"  Max within-state ACF: {acf_abs['max_within_acf']:.4f} (target 0.1889)")
        print(f"  Reduction: {acf_abs['reduction']:.1%} (target ≥26.8%)")

    # ------------------------------------------------------------------
    # Phase D: Churn stability
    # ------------------------------------------------------------------
    state_active = state_oos[active_mask]
    flips = int(np.sum(state_active[1:] != state_active[:-1]))
    avg_dwell = n_active / max(flips, 1)
    if verbose:
        print(f"\n[exp_4] Churn: {flips:,} flips, {n_active:,} active bars")
        print(f"  Avg dwell: {avg_dwell:.2f}h (target 5.72)")

    # ------------------------------------------------------------------
    # Phase E: MS-GARCH volatility forecast
    # ------------------------------------------------------------------
    sigma_hat_MS = compute_smoothed_ms_vol(xi_oos, sigma2_oos, span=1)
    sigma_smooth_MS = apply_ewma_smoothing(sigma_hat_MS, span=24)

    # Hourly RV proxy
    if ret_1min is not None and index_1h_oos is not None:
        from src.garch_benchmark import compute_hourly_rv
        ret_1min_oos = ret_1min[ret_1min.index >= pd.Timestamp("2021-01-01")]
        rv_hourly = compute_hourly_rv(ret_1min_oos, index_1h_oos)
        RV_smooth = apply_ewma_smoothing(rv_hourly.values, span=24)
    else:
        # Use absolute returns as RV proxy
        RV_smooth = apply_ewma_smoothing(np.abs(ret_1h_oos), span=24)

    # ------------------------------------------------------------------
    # OOS diagnostics
    # ------------------------------------------------------------------
    ann_factor = compute_annualisation_factor("1H")
    cond_vols = compute_conditional_volatility(ret_1h_oos, state_oos, ann_factor)
    alloc = {
        "Calm": float((state_oos == 0).mean() * 100),
        "Turbulent": float((state_oos == 1).mean() * 100),
        "Crisis": float((state_oos == 2).mean() * 100),
    }
    rcm = compute_rcm(xi_oos)
    bss = compute_bss(xi_oos, ret_1h_oos, threshold_from_returns=ret_1h_train)
    arch_res = compute_arch_lm(ret_1h_oos, state_oos, p["mu"], p["phi"], sigma2_oos)
    ks_res = compute_ks_tests(ret_1h_oos, state_oos)
    dwell = compute_expected_dwell_times(p["P"])

    if verbose:
        print(f"\n[exp_4] OOS Diagnostics:")
        print(f"  Regime allocation: Calm={alloc['Calm']:.1f}% "
              f"Turbulent={alloc['Turbulent']:.1f}% Crisis={alloc['Crisis']:.1f}%")
        print(f"  Conditional vol: {cond_vols[0]:.2f}% < {cond_vols[1]:.2f}% < {cond_vols[2]:.2f}%")
        print(f"  RCM: {rcm:.1f}%  BSS: {bss:.4f}")
        print(f"  ARCH-LM: LM={arch_res['LM_stat']:.2f} p={arch_res['LM_pval']:.4f}")
        print(f"  KS Calm/Turb: p={ks_res['calm_turb']['pval']:.2e}")
        print(f"  KS Turb/Crisis: p={ks_res['turb_crisis']['pval']:.2e}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    np.save("data/xi_filtered_1h_train.npy", xi_train_s)
    np.save("data/xi_filtered_1h_oos.npy", xi_oos)
    np.save("data/sigma2_1h_oos.npy", sigma2_oos)
    np.save("data/sigma_hat_MS_oos.npy", sigma_hat_MS)
    np.save("data/sigma_smooth_MS_oos.npy", sigma_smooth_MS)
    np.save("data/RV_smooth_oos.npy", RV_smooth)
    np.save("data/H_1h_oos.npy", H)
    np.save("data/H_tilde_1h_oos.npy", H_tilde)
    np.savez(
        "data/params_1h_tvtp.npz",
        mu=p["mu"], phi=p["phi"], omega=p["omega"],
        alpha=p["alpha"], beta=p["beta"], nu=p["nu"],
        P_matrix=p["P"], gamma_matrix=gamma_sorted,
    )

    diagnostics = {
        "model": "1H_TVTP",
        "loglik_static": float(loglik_static),
        "loglik_tvtp": float(loglik_tvtp),
        "aic_static": float(aic_static),
        "aic_tvtp": float(aic_tvtp),
        "delta_aic": float(delta_aic),
        "selected": "TVTP" if use_tvtp else "Static",
        "gamma_matrix": gamma_sorted.tolist(),
        "P_matrix": p["P"].tolist(),
        "dwell_times_hours": dwell,
        "mu": p["mu"].tolist(),
        "phi": p["phi"].tolist(),
        "nu": p["nu"].tolist(),
        "regime_allocation": alloc,
        "cond_vol_annualised": cond_vols,
        "RCM": float(rcm),
        "BSS": float(bss),
        "arch_lm": arch_res,
        "ks_tests": {
            "calm_turb_stat": ks_res["calm_turb"]["stat"],
            "calm_turb_pval": ks_res["calm_turb"]["pval"],
            "turb_crisis_stat": ks_res["turb_crisis"]["stat"],
            "turb_crisis_pval": ks_res["turb_crisis"]["pval"],
        },
        "acf_absorption": acf_abs,
        "churn_flips": flips,
        "churn_active_bars": n_active,
        "avg_dwell_hours": float(avg_dwell),
        "entropy_filter_fraction": float(1 - n_active / len(H_tilde)),
        "mean_H_tilde": float(np.nanmean(H_tilde)),
    }
    save_json(diagnostics, "results/diagnostics_1h.json")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_4] Complete in {elapsed:.1f}s")

    return {
        "decoded_params": p,
        "gamma_matrix": gamma_sorted,
        "xi_train": xi_train_s,
        "xi_oos": xi_oos,
        "sigma2_train": sigma2_train_s,
        "sigma2_oos": sigma2_oos,
        "sigma_smooth_MS": sigma_smooth_MS,
        "RV_smooth": RV_smooth,
        "H_tilde_oos": H_tilde,
        "state_oos": state_oos,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    ret_1h = pd.read_parquet("data/returns_1h.parquet")
    driver_1h = pd.read_parquet("data/tvtp_driver_1h.parquet").squeeze()
    split = pd.Timestamp("2021-01-01")

    ret_1h_train = ret_1h[ret_1h.index < split].values.astype(np.float64)
    ret_1h_oos = ret_1h[ret_1h.index >= split].values.astype(np.float64)
    d_train = driver_1h[driver_1h.index < split].values.astype(np.float64)
    d_oos = driver_1h[driver_1h.index >= split].values.astype(np.float64)
    idx_1h_oos = ret_1h[ret_1h.index >= split].index

    try:
        ret_1min = pd.read_parquet("data/returns_1min.parquet")
    except Exception:
        ret_1min = None

    run_1h_model(ret_1h_train, ret_1h_oos, d_train, d_oos,
                 ret_1min=ret_1min, index_1h_oos=idx_1h_oos, verbose=True)
