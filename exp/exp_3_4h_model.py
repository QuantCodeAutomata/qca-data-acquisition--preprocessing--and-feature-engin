"""
exp_3: 4H Meso-Scale AR(1)-MS-GARCH with TVTP.

Estimates static and TVTP models on 4H bars, selects TVTP via AIC,
and computes OOS diagnostics.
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
)
from src.diagnostics import (
    compute_rcm,
    compute_bss,
    compute_arch_lm,
    compute_ks_tests,
    compute_conditional_volatility,
    compute_shannon_entropy,
    compute_expected_dwell_times,
)
from src.utils import save_json, compute_annualisation_factor


def run_4h_model(
    ret_4h_train: np.ndarray,
    ret_4h_oos: np.ndarray,
    driver_4h_train: np.ndarray,
    driver_4h_oos: np.ndarray,
    n_restarts: int = 2,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Estimate and validate 4H TVTP MS-GARCH model.

    Parameters
    ----------
    ret_4h_train      : np.ndarray
    ret_4h_oos        : np.ndarray
    driver_4h_train   : np.ndarray  TVTP driver (training, already lagged)
    driver_4h_oos     : np.ndarray  TVTP driver (OOS)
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
    # Static model (baseline for AIC comparison)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_3] Estimating static 4H MS-GARCH ({len(ret_4h_train)} bars) …")

    static_result = estimate_static_model(
        ret_4h_train.astype(np.float64), n_restarts=n_restarts, seed=seed
    )
    loglik_static = static_result["loglik"]
    aic_static = static_result["AIC"]

    if verbose:
        print(f"  Static  log-lik: {loglik_static:.2f}  AIC: {aic_static:.2f}")

    # ------------------------------------------------------------------
    # TVTP model
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_3] Estimating TVTP 4H MS-GARCH …")

    tvtp_result = estimate_tvtp_model(
        ret_4h_train.astype(np.float64),
        driver_4h_train.astype(np.float64),
        theta_static_init=static_result["theta_best"],
        n_restarts=n_restarts,
        seed=seed,
    )
    loglik_tvtp = tvtp_result["loglik"]
    aic_tvtp = tvtp_result["AIC"]
    delta_aic = aic_static - aic_tvtp

    if verbose:
        print(f"  TVTP    log-lik: {loglik_tvtp:.2f}  AIC: {aic_tvtp:.2f}")
        print(f"  ΔAIC (static - TVTP) = {delta_aic:.1f}  (>0 → TVTP selected)")
        selected = "TVTP" if delta_aic > 10 else "Static"
        print(f"  Selected model: {selected}")

    # Use TVTP if ΔAIC > 10, else static
    use_tvtp = delta_aic > 0
    if use_tvtp:
        best_result = tvtp_result
        gamma_matrix = tvtp_result["gamma_matrix"]
    else:
        best_result = static_result
        gamma_matrix = np.zeros((3, 3))

    p_raw = best_result["decoded_params"]
    xi_train_raw = best_result["xi_filtered"]
    sigma2_train_raw = best_result["sigma2"]

    # State sorting
    p_sorted = sort_states_by_variance(p_raw, xi_train_raw, ret_4h_train)

    # Reorder gamma matrix if states were reordered
    sort_idx = p_sorted.get("sort_idx", np.array([0, 1, 2]))
    gamma_sorted = gamma_matrix[np.ix_(sort_idx, sort_idx)]

    # Re-run filter with sorted params
    p = p_sorted
    if use_tvtp:
        ll_train, xi_train_s, sigma2_train_s = hamilton_filter_tvtp(
            ret_4h_train.astype(np.float64),
            p["A_matrix"].flatten().astype(np.float64),
            gamma_sorted.flatten().astype(np.float64),
            driver_4h_train.astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )
    else:
        from src.ms_garch import hamilton_filter_static
        ll_train, xi_train_s, sigma2_train_s = hamilton_filter_static(
            ret_4h_train.astype(np.float64),
            p["P"].flatten().astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )

    if verbose:
        P = p["P"]
        print("\n[exp_3] Sorted transition matrix (average/baseline):")
        for i in range(3):
            print(f"  row {i}: {P[i]}")
        dwell = compute_expected_dwell_times(P)
        print(f"  Dwell: Calm={dwell[0]:.1f} 4H-bars, Turbulent={dwell[1]:.1f}, Crisis={dwell[2]:.1f}")

    # ------------------------------------------------------------------
    # OOS filter
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[exp_3] Running OOS filter ({len(ret_4h_oos)} bars) …")

    last_sigma2 = sigma2_train_s[-1]
    last_xi = xi_train_s[-1]

    _, xi_oos, sigma2_oos = run_oos_filter_tvtp(
        ret_4h_oos.astype(np.float64),
        driver_4h_oos.astype(np.float64),
        p,
        gamma_sorted,
        last_sigma2,
        last_xi,
    )

    # ------------------------------------------------------------------
    # OOS diagnostics
    # ------------------------------------------------------------------
    state_oos = np.argmax(xi_oos, axis=1)
    ann_factor = compute_annualisation_factor("4H")

    cond_vols = compute_conditional_volatility(ret_4h_oos, state_oos, ann_factor)
    alloc = {
        "Calm": float((state_oos == 0).mean() * 100),
        "Turbulent": float((state_oos == 1).mean() * 100),
        "Crisis": float((state_oos == 2).mean() * 100),
    }
    rcm = compute_rcm(xi_oos)
    bss = compute_bss(xi_oos, ret_4h_oos, threshold_from_returns=ret_4h_train)
    arch_res = compute_arch_lm(ret_4h_oos, state_oos, p["mu"], p["phi"], sigma2_oos)
    ks_res = compute_ks_tests(ret_4h_oos, state_oos)
    dwell = compute_expected_dwell_times(p["P"])
    H, H_tilde = compute_shannon_entropy(xi_oos)

    if verbose:
        print(f"\n[exp_3] OOS Diagnostics:")
        print(f"  Regime allocation: Calm={alloc['Calm']:.1f}% "
              f"Turbulent={alloc['Turbulent']:.1f}% Crisis={alloc['Crisis']:.1f}%")
        print(f"  Conditional vol: {cond_vols[0]:.2f}% < {cond_vols[1]:.2f}% < {cond_vols[2]:.2f}%")
        print(f"  RCM: {rcm:.1f}%  BSS: {bss:.4f}")
        print(f"  ARCH-LM: LM={arch_res['LM_stat']:.2f} p={arch_res['LM_pval']:.4f}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    np.save("data/xi_filtered_4h_train.npy", xi_train_s)
    np.save("data/xi_filtered_4h_oos.npy", xi_oos)
    np.save("data/sigma2_4h_oos.npy", sigma2_oos)
    np.savez(
        "data/params_4h_tvtp.npz",
        mu=p["mu"], phi=p["phi"], omega=p["omega"],
        alpha=p["alpha"], beta=p["beta"], nu=p["nu"],
        P_matrix=p["P"], gamma_matrix=gamma_sorted,
    )

    diagnostics = {
        "model": "4H_TVTP",
        "loglik_static": float(loglik_static),
        "loglik_tvtp": float(loglik_tvtp),
        "aic_static": float(aic_static),
        "aic_tvtp": float(aic_tvtp),
        "delta_aic": float(delta_aic),
        "selected": "TVTP" if use_tvtp else "Static",
        "gamma_matrix": gamma_sorted.tolist(),
        "P_matrix": p["P"].tolist(),
        "dwell_times_4h_bars": dwell,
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
    }
    save_json(diagnostics, "results/diagnostics_4h.json")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_3] Complete in {elapsed:.1f}s")

    return {
        "decoded_params": p,
        "gamma_matrix": gamma_sorted,
        "xi_train": xi_train_s,
        "xi_oos": xi_oos,
        "sigma2_train": sigma2_train_s,
        "sigma2_oos": sigma2_oos,
        "diagnostics": diagnostics,
        "H_tilde_oos": H_tilde,
        "state_oos": state_oos,
    }


if __name__ == "__main__":
    ret_4h = pd.read_parquet("data/returns_4h.parquet")
    driver_4h = pd.read_parquet("data/tvtp_driver_4h.parquet").squeeze()
    split = pd.Timestamp("2021-01-01")

    ret_4h_train = ret_4h[ret_4h.index < split].values.astype(np.float64)
    ret_4h_oos = ret_4h[ret_4h.index >= split].values.astype(np.float64)
    d_train = driver_4h[driver_4h.index < split].values.astype(np.float64)
    d_oos = driver_4h[driver_4h.index >= split].values.astype(np.float64)

    run_4h_model(ret_4h_train, ret_4h_oos, d_train, d_oos, verbose=True)
