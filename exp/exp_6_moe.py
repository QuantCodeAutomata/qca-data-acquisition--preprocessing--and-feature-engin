"""
exp_6: 27-Expert Mixture-of-Experts Routing Architecture and IC Test (H2).

Constructs the joint probability tensor, trains 27 expert RidgeCV models,
generates soft-weighted predictions, computes Spearman IC (H2),
meta-regime attribution, and rolling IC series.
"""

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.moe_routing import (
    build_joint_tensor,
    build_feature_matrix,
    train_experts,
    predict_moe,
    compute_spearman_ic_stats,
    compute_rolling_ic,
    compute_meta_regime_attribution,
    compute_cross_scale_disagreement,
)
from src.utils import (
    save_json,
    forward_fill_to_index,
    compute_smoothed_ms_vol,
)
from src.diagnostics import compute_shannon_entropy


def forward_fill_probs(
    xi_series: np.ndarray,
    src_index: pd.DatetimeIndex,
    tgt_index: pd.DatetimeIndex,
    lag: int = 1,
) -> np.ndarray:
    """
    Forward-fill K-dimensional probability matrix from src_index to tgt_index.

    Shifts source by `lag` periods before filling to enforce causality.

    Parameters
    ----------
    xi_series  : np.ndarray  (T_src, K)
    src_index  : pd.DatetimeIndex  length T_src
    tgt_index  : pd.DatetimeIndex  length T_tgt
    lag        : int

    Returns
    -------
    np.ndarray  (T_tgt, K)
    """
    K = xi_series.shape[1]
    result = np.zeros((len(tgt_index), K))

    for k in range(K):
        s = pd.Series(xi_series[:, k], index=src_index)
        s_lagged = s.shift(lag)
        filled = s_lagged.reindex(tgt_index.union(s_lagged.index)).ffill()
        result[:, k] = filled.reindex(tgt_index).fillna(0.0).values

    return result


def run_moe(
    ret_1h_oos: np.ndarray,
    ret_1h_train: np.ndarray,
    xi_1h_train: np.ndarray,
    xi_1h_oos: np.ndarray,
    xi_4h_train: np.ndarray,
    xi_4h_oos: np.ndarray,
    xi_1d_train: np.ndarray,
    xi_1d_oos: np.ndarray,
    H_tilde_1h_oos: np.ndarray,
    sigma2_1h_train: np.ndarray,
    sigma2_1h_oos: np.ndarray,
    sigma2_4h_oos: np.ndarray = None,
    sigma2_1d_oos: np.ndarray = None,
    index_1h_train: pd.DatetimeIndex = None,
    index_4h_train: pd.DatetimeIndex = None,
    index_1d_train: pd.DatetimeIndex = None,
    index_1h_oos: pd.DatetimeIndex = None,
    index_4h_oos: pd.DatetimeIndex = None,
    index_1d_oos: pd.DatetimeIndex = None,
    vix_z_oos: np.ndarray = None,
    yield_z_oos: np.ndarray = None,
    macro_stress_oos: np.ndarray = None,
    dow_feat_oos: np.ndarray = None,
    hour_feat_oos: np.ndarray = None,
    verbose: bool = True,
) -> dict:
    """
    Run the full MoE routing pipeline.

    Parameters
    ----------
    See module description.

    Returns
    -------
    dict with predictions, IC results, meta-regime attribution
    """
    t0 = time.time()
    T_train = len(ret_1h_train)
    T_oos = len(ret_1h_oos)

    if verbose:
        print(f"[exp_6] Building joint probability tensors …")

    # ------------------------------------------------------------------
    # Phase A: Forward-fill 1D and 4H probs to 1H index
    # ------------------------------------------------------------------
    if index_1h_oos is not None and index_4h_oos is not None and index_1d_oos is not None:
        pi_4h_h_oos = forward_fill_probs(xi_4h_oos, index_4h_oos, index_1h_oos, lag=1)
        pi_1d_h_oos = forward_fill_probs(xi_1d_oos, index_1d_oos, index_1h_oos, lag=1)
    else:
        pi_4h_h_oos = xi_4h_oos[:T_oos] if len(xi_4h_oos) >= T_oos else np.tile(xi_4h_oos[-1], (T_oos, 1))
        pi_1d_h_oos = xi_1d_oos[:T_oos] if len(xi_1d_oos) >= T_oos else np.tile(xi_1d_oos[-1], (T_oos, 1))

    pi_1h_h_oos = xi_1h_oos[:T_oos]

    # Similarly for training
    if index_1h_train is not None and index_4h_train is not None and index_1d_train is not None:
        pi_4h_h_train = forward_fill_probs(xi_4h_train, index_4h_train, index_1h_train, lag=1)
        pi_1d_h_train = forward_fill_probs(xi_1d_train, index_1d_train, index_1h_train, lag=1)
    else:
        pi_4h_h_train = np.tile(np.array([0.6, 0.3, 0.1]), (T_train, 1))
        pi_1d_h_train = np.tile(np.array([0.7, 0.2, 0.1]), (T_train, 1))

    pi_1h_h_train = xi_1h_train[:T_train]

    # ------------------------------------------------------------------
    # Phase B: Joint probability tensor
    # ------------------------------------------------------------------
    P_routing_oos = build_joint_tensor(pi_1d_h_oos, pi_4h_h_oos, pi_1h_h_oos)
    P_routing_train = build_joint_tensor(pi_1d_h_train, pi_4h_h_train, pi_1h_h_train)

    # ------------------------------------------------------------------
    # Phase C: Feature matrices
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_6] Building feature matrices (47 features) …")

    # Compute entropy for all scales
    H_1d_train, H_tilde_1d_train = compute_shannon_entropy(pi_1d_h_train)
    H_4h_train, H_tilde_4h_train = compute_shannon_entropy(pi_4h_h_train)
    H_1h_train, H_tilde_1h_train = compute_shannon_entropy(pi_1h_h_train)

    H_1d_oos, H_tilde_1d_oos = compute_shannon_entropy(pi_1d_h_oos)
    H_4h_oos, H_tilde_4h_oos = compute_shannon_entropy(pi_4h_h_oos)
    H_1h_oos_full, H_tilde_1h_oos_full = compute_shannon_entropy(pi_1h_h_oos)

    # Volatility forecasts
    sigma_ms_1h_train = compute_smoothed_ms_vol(pi_1h_h_train, sigma2_1h_train, span=1)
    sigma_ms_1h_oos = compute_smoothed_ms_vol(pi_1h_h_oos, sigma2_1h_oos, span=1)

    ones_train = np.ones(T_train)
    ones_oos = np.ones(T_oos)

    if sigma2_4h_oos is not None and len(sigma2_4h_oos) > 0:
        if index_1h_oos is not None and index_4h_oos is not None:
            sig_4h_oos_raw = compute_smoothed_ms_vol(xi_4h_oos, sigma2_4h_oos, span=1)
            s4h = pd.Series(sig_4h_oos_raw, index=index_4h_oos)
            s4h_filled = s4h.shift(1).reindex(index_1h_oos.union(s4h.index)).ffill().reindex(index_1h_oos).fillna(0.0).values
            sigma_ms_4h_oos = s4h_filled
        else:
            sigma_ms_4h_oos = np.full(T_oos, sigma_ms_1h_oos.mean())
    else:
        sigma_ms_4h_oos = sigma_ms_1h_oos.copy()

    if sigma2_1d_oos is not None and len(sigma2_1d_oos) > 0:
        if index_1h_oos is not None and index_1d_oos is not None:
            sig_1d_oos_raw = compute_smoothed_ms_vol(xi_1d_oos, sigma2_1d_oos, span=1)
            s1d = pd.Series(sig_1d_oos_raw, index=index_1d_oos)
            s1d_filled = s1d.shift(1).reindex(index_1h_oos.union(s1d.index)).ffill().reindex(index_1h_oos).fillna(0.0).values
            sigma_ms_1d_oos = s1d_filled
        else:
            sigma_ms_1d_oos = np.full(T_oos, sigma_ms_1h_oos.mean())
    else:
        sigma_ms_1d_oos = sigma_ms_1h_oos.copy()

    vix_z = vix_z_oos if vix_z_oos is not None else np.zeros(T_oos)
    yield_z = yield_z_oos if yield_z_oos is not None else np.zeros(T_oos)
    macro = macro_stress_oos if macro_stress_oos is not None else np.zeros(T_oos)
    dow = dow_feat_oos if dow_feat_oos is not None else np.zeros(T_oos)
    hour = hour_feat_oos if hour_feat_oos is not None else np.zeros(T_oos)

    X_train = build_feature_matrix(
        pi_1d=pi_1d_h_train, pi_4h=pi_4h_h_train, pi_1h=pi_1h_h_train,
        H_1d=H_1d_train, H_4h=H_4h_train, H_1h=H_1h_train,
        returns_1h=ret_1h_train,
        vix_z=np.zeros(T_train), yield_z=np.zeros(T_train),
        macro_stress=np.zeros(T_train), dow_feat=np.zeros(T_train), hour_feat=np.zeros(T_train),
        sigma_ms_1d=sigma_ms_1h_train, sigma_ms_4h=sigma_ms_1h_train, sigma_ms_1h=sigma_ms_1h_train,
    )

    X_oos = build_feature_matrix(
        pi_1d=pi_1d_h_oos, pi_4h=pi_4h_h_oos, pi_1h=pi_1h_h_oos,
        H_1d=H_1d_oos, H_4h=H_4h_oos, H_1h=H_1h_oos_full,
        returns_1h=ret_1h_oos,
        vix_z=vix_z, yield_z=yield_z, macro_stress=macro, dow_feat=dow, hour_feat=hour,
        sigma_ms_1d=sigma_ms_1d_oos, sigma_ms_4h=sigma_ms_4h_oos, sigma_ms_1h=sigma_ms_1h_oos,
    )

    y_train = np.roll(ret_1h_train, -1)  # target: next-period return
    y_train[-1] = 0.0

    # ------------------------------------------------------------------
    # Phase D: Train experts
    # ------------------------------------------------------------------
    if verbose:
        print("[exp_6] Training 27 expert models …")

    experts, scalers, global_model, global_scaler = train_experts(
        X_train, y_train, P_routing_train, min_obs=1000
    )

    n_custom = sum(1 for idx in range(27) if experts[idx] is not global_model)
    if verbose:
        print(f"  Custom experts: {n_custom}/27  (global fallback for sparse states)")

    # ------------------------------------------------------------------
    # MoE predictions (OOS)
    # ------------------------------------------------------------------
    if verbose:
        print(f"[exp_6] Generating {T_oos} OOS MoE predictions …")

    predictions = predict_moe(
        X_oos, P_routing_oos, H_tilde_1h_oos,
        experts, scalers, global_model, global_scaler,
        entropy_threshold=0.85,
    )

    # Target: next-bar OOS return
    returns_target = np.roll(ret_1h_oos, -1)
    returns_target[-1] = 0.0

    # ------------------------------------------------------------------
    # Phase E: H2 Spearman IC
    # ------------------------------------------------------------------
    ic_results = compute_spearman_ic_stats(predictions, returns_target)

    if verbose:
        print(f"\n[exp_6] Spearman IC = {ic_results['IC']:.4f}  (target +0.0252)")
        print(f"  t-stat = {ic_results['t_stat']:.4f}  p = {ic_results['p_value']:.2e}  "
              f"(target p=6.75e-5)")
        if ic_results["IC"] is not None and not float('nan') == ic_results["IC"]:
            if ic_results["IC"] > 0:
                print("  ✓ H2 supported: MoE provides positive directional IC")
            else:
                print("  ✗ H2: IC non-positive")

    # ------------------------------------------------------------------
    # Phase F: Rolling IC
    # ------------------------------------------------------------------
    rolling_ic = compute_rolling_ic(predictions, returns_target, window=500)

    # ------------------------------------------------------------------
    # Phase G: Meta-regime attribution
    # ------------------------------------------------------------------
    meta_regime = compute_meta_regime_attribution(predictions, returns_target, P_routing_oos)

    if verbose:
        print("\n[exp_6] Meta-regime attribution:")
        for name, vals in meta_regime.items():
            ic_str = f"{vals['IC']:.4f}" if vals["IC"] is not None else "N/A"
            print(f"  {name}: freq={vals['frequency']:.1%}  IC={ic_str}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs("data", exist_ok=True)
    np.save("data/P_routing_oos.npy", P_routing_oos)
    np.save("data/predictions_oos.npy", predictions)
    np.save("data/rolling_ic_500h.npy", rolling_ic)

    results = {
        "IC": ic_results["IC"],
        "t_stat": ic_results["t_stat"],
        "p_value": ic_results["p_value"],
        "n_active": ic_results["n_active"],
        "n_total": ic_results["n_total"],
        "n_custom_experts": n_custom,
        "meta_regime_attribution": {
            k: {"frequency": v["frequency"], "IC": v["IC"], "n_bars": v["n_bars"]}
            for k, v in meta_regime.items()
        },
    }
    save_json(results, "results/ic_results.json")

    elapsed = time.time() - t0
    if verbose:
        print(f"\n[exp_6] Complete in {elapsed:.1f}s")

    return {
        "predictions": predictions,
        "P_routing_oos": P_routing_oos,
        "rolling_ic": rolling_ic,
        "ic_results": ic_results,
        "meta_regime": meta_regime,
        "X_oos": X_oos,
    }


if __name__ == "__main__":
    split = pd.Timestamp("2021-01-01")
    ret_1h = pd.read_parquet("data/returns_1h.parquet")
    ret_1h_train_s = ret_1h[ret_1h.index < split]
    ret_1h_oos_s = ret_1h[ret_1h.index >= split]

    xi_1h_train = np.load("data/xi_filtered_1h_train.npy")
    xi_1h_oos = np.load("data/xi_filtered_1h_oos.npy")
    xi_4h_train = np.load("data/xi_filtered_4h_train.npy")
    xi_4h_oos = np.load("data/xi_filtered_4h_oos.npy")
    xi_1d_train = np.load("data/xi_filtered_1d_train.npy")
    xi_1d_oos = np.load("data/xi_filtered_1d_oos.npy")
    H_tilde = np.load("data/H_tilde_1h_oos.npy")
    sigma2_1h_train = np.load("data/sigma2_1d_train.npy")  # placeholder
    sigma2_1h_oos = np.load("data/sigma2_1h_oos.npy")

    ret_4h = pd.read_parquet("data/returns_4h.parquet")
    ret_1d = pd.read_parquet("data/returns_1d.parquet")

    run_moe(
        ret_1h_oos=ret_1h_oos_s.values.astype(np.float64),
        ret_1h_train=ret_1h_train_s.values.astype(np.float64),
        xi_1h_train=xi_1h_train,
        xi_1h_oos=xi_1h_oos,
        xi_4h_train=xi_4h_train,
        xi_4h_oos=xi_4h_oos,
        xi_1d_train=xi_1d_train,
        xi_1d_oos=xi_1d_oos,
        H_tilde_1h_oos=H_tilde,
        sigma2_1h_train=sigma2_1h_train[:len(ret_1h_train_s)],
        sigma2_1h_oos=sigma2_1h_oos,
        index_1h_train=ret_1h_train_s.index,
        index_4h_train=ret_4h[ret_4h.index < split].index,
        index_1d_train=ret_1d[ret_1d.index < split].index,
        index_1h_oos=ret_1h_oos_s.index,
        index_4h_oos=ret_4h[ret_4h.index >= split].index,
        index_1d_oos=ret_1d[ret_1d.index >= split].index,
        verbose=True,
    )
