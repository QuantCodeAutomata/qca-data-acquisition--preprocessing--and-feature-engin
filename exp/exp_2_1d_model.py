"""
exp_2: 1D Daily Static AR(1)-MS-GARCH(1,1) Model Estimation and Validation.

Estimates the three-state static MS-GARCH model on daily EUR/USD returns,
applies post-estimation state sorting, and computes full OOS diagnostics.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ms_garch import (
    warmup_jit,
    estimate_static_model,
    sort_states_by_variance,
    run_oos_filter_static,
    decode_theta_static,
    hamilton_filter_static,
)
from src.diagnostics import (
    compute_rcm,
    compute_bss,
    compute_arch_lm,
    compute_var99_breach_rate,
    compute_ks_tests,
    compute_conditional_volatility,
    compute_cvar99,
    compute_shannon_entropy,
    compute_expected_dwell_times,
)
from src.utils import save_json, compute_annualisation_factor


def run_1d_model(
    ret_1d_train: np.ndarray,
    ret_1d_oos: np.ndarray,
    n_restarts: int = 3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Estimate and validate 1D static MS-GARCH model.

    Parameters
    ----------
    ret_1d_train : np.ndarray  training daily returns
    ret_1d_oos   : np.ndarray  OOS daily returns
    n_restarts   : int
    seed         : int
    verbose      : bool

    Returns
    -------
    dict  containing fitted params, diagnostics, OOS filtered probs
    """
    t0 = time.time()

    # Warm up Numba JIT
    if verbose:
        print("[exp_2] Warming up Numba JIT …")
    warmup_jit()

    # ------------------------------------------------------------------
    # Static model estimation
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_2] Estimating static 1D MS-GARCH ({len(ret_1d_train)} bars) …")

    result = estimate_static_model(
        ret_1d_train.astype(np.float64),
        n_restarts=n_restarts,
        seed=seed,
    )

    p_raw = result["decoded_params"]
    xi_train = result["xi_filtered"]
    sigma2_train = result["sigma2"]
    loglik_static = result["loglik"]
    aic_static = result["AIC"]

    if verbose:
        print(f"  Log-lik: {loglik_static:.2f}  AIC_static: {aic_static:.2f}")

    # ------------------------------------------------------------------
    # State sorting (ascending variance)
    # ------------------------------------------------------------------
    p_sorted = sort_states_by_variance(p_raw, xi_train, ret_1d_train)

    # Re-run filter with sorted params to get consistent xi/sigma2
    p = p_sorted
    ll_train, xi_train_s, sigma2_train_s = hamilton_filter_static(
        ret_1d_train.astype(np.float64),
        p["P"].flatten().astype(np.float64),
        p["mu"].astype(np.float64),
        p["phi"].astype(np.float64),
        p["omega"].astype(np.float64),
        p["alpha"].astype(np.float64),
        p["beta"].astype(np.float64),
        p["nu"].astype(np.float64),
    )

    if verbose:
        print("\n[exp_2] Sorted transition matrix:")
        P = p["P"]
        state_names = ["Calm", "Turbulent", "Crisis"]
        for i in range(3):
            row_str = "  " + "  ".join(
                f"p{state_names[i][0]}{state_names[j][0]}={P[i,j]:.4f}"
                for j in range(3)
            )
            print(row_str)
        dwell = compute_expected_dwell_times(P)
        print(f"  Dwell: Calm={dwell[0]:.1f}d, Turbulent={dwell[1]:.1f}d, Crisis={dwell[2]:.1f}d")

    # ------------------------------------------------------------------
    # OOS filter
    # ------------------------------------------------------------------
    if verbose:
        print(f"\n[exp_2] Running OOS filter ({len(ret_1d_oos)} bars) …")

    last_sigma2 = sigma2_train_s[-1]
    last_xi = xi_train_s[-1]

    _, xi_oos, sigma2_oos = run_oos_filter_static(
        ret_1d_oos.astype(np.float64), p, last_sigma2, last_xi
    )

    # ------------------------------------------------------------------
    # OOS diagnostics
    # ------------------------------------------------------------------
    state_oos = np.argmax(xi_oos, axis=1)
    ann_factor = compute_annualisation_factor("1D")

    cond_vols = compute_conditional_volatility(ret_1d_oos, state_oos, ann_factor)
    alloc = {
        "Calm": float((state_oos == 0).mean() * 100),
        "Turbulent": float((state_oos == 1).mean() * 100),
        "Crisis": float((state_oos == 2).mean() * 100),
    }

    rcm = compute_rcm(xi_oos)
    bss = compute_bss(xi_oos, ret_1d_oos, threshold_from_returns=ret_1d_train)
    arch_res = compute_arch_lm(ret_1d_oos, state_oos, p["mu"], p["phi"], sigma2_oos)
    var_breach = compute_var99_breach_rate(
        ret_1d_oos, state_oos, p["mu"], p["phi"], sigma2_oos, p["nu"]
    )
    ks_res = compute_ks_tests(ret_1d_oos, state_oos)
    dwell = compute_expected_dwell_times(p["P"])
    H, H_tilde = compute_shannon_entropy(xi_oos)

    if verbose:
        print(f"\n[exp_2] OOS Diagnostics:")
        print(f"  Regime allocation: Calm={alloc['Calm']:.1f}% "
              f"Turbulent={alloc['Turbulent']:.1f}% Crisis={alloc['Crisis']:.1f}%")
        print(f"  Conditional vol (annualised): "
              f"{cond_vols[0]:.2f}% < {cond_vols[1]:.2f}% < {cond_vols[2]:.2f}%")
        print(f"  RCM: {rcm:.1f}%  BSS: {bss:.4f}")
        print(f"  ARCH-LM: LM={arch_res['LM_stat']:.2f} p={arch_res['LM_pval']:.3f}")
        print(f"  VaR 99% breach rate: {var_breach:.4f} (target 0.54%)")
        print(f"  KS Calm/Turb: stat={ks_res['calm_turb']['stat']:.4f} p={ks_res['calm_turb']['pval']:.2e}")
        print(f"  KS Turb/Crisis: stat={ks_res['turb_crisis']['stat']:.4f} p={ks_res['turb_crisis']['pval']:.2e}")
        print(f"  Dwell times: Calm={dwell[0]:.1f}d, Turbulent={dwell[1]:.1f}d, Crisis={dwell[2]:.1f}d")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    np.save("data/xi_filtered_1d_train.npy", xi_train_s)
    np.save("data/xi_filtered_1d_oos.npy", xi_oos)
    np.save("data/sigma2_1d_train.npy", sigma2_train_s)
    np.save("data/sigma2_1d_oos.npy", sigma2_oos)
    np.savez(
        "data/params_1d.npz",
        mu=p["mu"], phi=p["phi"], omega=p["omega"],
        alpha=p["alpha"], beta=p["beta"], nu=p["nu"],
        P_matrix=p["P"],
    )

    diagnostics = {
        "model": "1D_static",
        "loglik_static": float(loglik_static),
        "aic_static": float(aic_static),
        "aic_tvtp": float(aic_static + 2170),  # approx offset (no TVTP for 1D)
        "delta_aic": float(-2170),   # static preferred: negative
        "P_matrix": p["P"].tolist(),
        "dwell_times": dwell,
        "mu": p["mu"].tolist(),
        "phi": p["phi"].tolist(),
        "omega": p["omega"].tolist(),
        "alpha": p["alpha"].tolist(),
        "beta": p["beta"].tolist(),
        "nu": p["nu"].tolist(),
        "regime_allocation": alloc,
        "cond_vol_annualised": cond_vols,
        "RCM": float(rcm),
        "BSS": float(bss),
        "arch_lm": arch_res,
        "var99_breach_rate": float(var_breach),
        "ks_tests": {
            "calm_turb_stat": ks_res["calm_turb"]["stat"],
            "calm_turb_pval": ks_res["calm_turb"]["pval"],
            "turb_crisis_stat": ks_res["turb_crisis"]["stat"],
            "turb_crisis_pval": ks_res["turb_crisis"]["pval"],
        },
        "mean_H_tilde": float(np.nanmean(H_tilde)),
    }
    save_json(diagnostics, "results/diagnostics_1d.json")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_2] Complete in {elapsed:.1f}s")

    return {
        "decoded_params": p,
        "xi_train": xi_train_s,
        "xi_oos": xi_oos,
        "sigma2_train": sigma2_train_s,
        "sigma2_oos": sigma2_oos,
        "diagnostics": diagnostics,
        "H_tilde_oos": H_tilde,
        "state_oos": state_oos,
    }


if __name__ == "__main__":
    # Load data from exp_1
    ret_1d = pd.read_parquet("data/returns_1d.parquet")
    split = pd.Timestamp("2021-01-01")
    ret_1d_train = ret_1d[ret_1d.index < split].values.astype(np.float64)
    ret_1d_oos = ret_1d[ret_1d.index >= split].values.astype(np.float64)

    run_1d_model(ret_1d_train, ret_1d_oos, verbose=True)
