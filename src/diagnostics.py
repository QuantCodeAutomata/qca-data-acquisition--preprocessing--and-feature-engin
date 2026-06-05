"""
Diagnostic tests for MS-GARCH model validation (exp_7).
RCM, BSS, ARCH-LM, VaR, KS tests, conditional vol, CVaR, ACF absorption.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, t as student_t
from statsmodels.stats.diagnostic import het_arch


def compute_rcm(xi_filtered: np.ndarray) -> float:
    """
    Regime Classification Measure (RCM).

    RCM = 100 * [1 - 1.5 * mean_t(sum_k pi_k * (1 - pi_k))]

    High RCM → crisp regime assignments.

    Parameters
    ----------
    xi_filtered : np.ndarray  shape (T, K)

    Returns
    -------
    float
    """
    T, K = xi_filtered.shape
    gini = np.sum(xi_filtered * (1.0 - xi_filtered), axis=1)  # (T,)
    return float(100.0 * (1.0 - 1.5 * gini.mean()))


def compute_bss(
    xi_filtered: np.ndarray,
    returns: np.ndarray,
    threshold_percentile: int = 85,
    threshold_from_returns: Optional[np.ndarray] = None,
) -> float:
    """
    Brier Skill Score for crisis prediction.

    BSS = 1 - BS_model / BS_ref
    where BS_ref = p_bar * (1 - p_bar).

    Parameters
    ----------
    xi_filtered             : np.ndarray  (T, K), filtered state probs
    returns                 : np.ndarray  (T,) OOS returns
    threshold_percentile    : int         percentile for binary event (default 85)
    threshold_from_returns  : optional     if given, threshold computed from this (training set)

    Returns
    -------
    float  BSS
    """
    ref = threshold_from_returns if threshold_from_returns is not None else returns
    threshold = np.percentile(np.abs(ref), threshold_percentile)
    y_t = (np.abs(returns) > threshold).astype(float)

    p_t = xi_filtered[:, 2]  # Crisis probability
    p_bar = float(p_t.mean())

    if p_bar <= 1e-8 or p_bar >= 1 - 1e-8:
        return 0.0

    bs_model = float(np.mean((p_t - y_t) ** 2))
    bs_ref = p_bar * (1.0 - p_bar)
    return float(1.0 - bs_model / bs_ref)


def compute_arch_lm(
    returns: np.ndarray,
    state_assignments: np.ndarray,
    mu_params: np.ndarray,
    phi_params: np.ndarray,
    sigma2_oos: np.ndarray,
    nlags: int = 5,
) -> Dict:
    """
    ARCH-LM test on standardised residuals from MS-GARCH.

    Parameters
    ----------
    returns          : np.ndarray  (T,) OOS returns
    state_assignments: np.ndarray  (T,) most-probable state index per bar
    mu_params        : np.ndarray  (K,) AR(1) intercepts
    phi_params       : np.ndarray  (K,) AR(1) coefficients
    sigma2_oos       : np.ndarray  (T, K) conditional variances
    nlags            : int

    Returns
    -------
    dict  {LM_stat, LM_pval, F_stat, F_pval}
    """
    T = len(returns)
    std_resid = np.zeros(T)

    for t in range(1, T):
        k = int(state_assignments[t])
        r_prev = returns[t - 1]
        eps_t = returns[t] - mu_params[k] - phi_params[k] * r_prev
        sigma_t = math.sqrt(max(sigma2_oos[t, k], 1e-8))
        std_resid[t] = eps_t / sigma_t

    std_resid_sq = std_resid[1:] ** 2  # skip t=0

    try:
        lm_stat, lm_pval, f_stat, f_pval = het_arch(std_resid_sq, nlags=nlags)
    except Exception:
        lm_stat, lm_pval, f_stat, f_pval = np.nan, np.nan, np.nan, np.nan

    return {
        "LM_stat": float(lm_stat) if np.isfinite(lm_stat) else np.nan,
        "LM_pval": float(lm_pval) if np.isfinite(lm_pval) else np.nan,
        "F_stat": float(f_stat) if np.isfinite(f_stat) else np.nan,
        "F_pval": float(f_pval) if np.isfinite(f_pval) else np.nan,
    }


def compute_var99_breach_rate(
    returns_oos: np.ndarray,
    state_assignments: np.ndarray,
    mu_params: np.ndarray,
    phi_params: np.ndarray,
    sigma2_oos: np.ndarray,
    nu_params: np.ndarray,
) -> float:
    """
    Compute VaR 99% breach rate (unconditional coverage).

    VaR_99_t = -(mu[s] + t_ppf(0.01, nu[s]) * sqrt(sigma2[t, s]))

    Parameters
    ----------
    returns_oos      : np.ndarray  (T,)
    state_assignments: np.ndarray  (T,) mode state
    mu_params        : np.ndarray  (K,)
    phi_params       : np.ndarray  (K,)
    sigma2_oos       : np.ndarray  (T, K)
    nu_params        : np.ndarray  (K,) degrees of freedom

    Returns
    -------
    float  breach rate
    """
    T = len(returns_oos)
    breaches = 0

    for t in range(T):
        k = int(state_assignments[t])
        nu_k = float(nu_params[k])
        sigma_k = math.sqrt(max(sigma2_oos[t, k], 1e-8))
        t_q = float(student_t.ppf(0.01, df=nu_k))
        var_99 = -(mu_params[k] + t_q * sigma_k)
        if returns_oos[t] < -var_99:
            breaches += 1

    return float(breaches / T)


def compute_ks_tests(
    returns_oos: np.ndarray,
    state_assignments: np.ndarray,
) -> Dict:
    """
    Two-sample KS tests for distributional purity between regimes.

    Parameters
    ----------
    returns_oos      : np.ndarray  (T,)
    state_assignments: np.ndarray  (T,) integer state labels

    Returns
    -------
    dict  calm_turb, turb_crisis, calm_crisis – each {stat, pval}
    """
    abs_calm = np.abs(returns_oos[state_assignments == 0])
    abs_turb = np.abs(returns_oos[state_assignments == 1])
    abs_crisis = np.abs(returns_oos[state_assignments == 2])

    def safe_ks(a, b):
        if len(a) < 2 or len(b) < 2:
            return {"stat": np.nan, "pval": np.nan}
        stat, pval = ks_2samp(a, b)
        return {"stat": float(stat), "pval": float(pval)}

    return {
        "calm_turb": safe_ks(abs_calm, abs_turb),
        "turb_crisis": safe_ks(abs_turb, abs_crisis),
        "calm_crisis": safe_ks(abs_calm, abs_crisis),
    }


def compute_conditional_volatility(
    returns_oos: np.ndarray,
    state_assignments: np.ndarray,
    ann_factor: float,
) -> List[float]:
    """
    Compute annualised conditional volatility per regime.

    Parameters
    ----------
    returns_oos   : np.ndarray  (T,)
    state_assignments : np.ndarray  (T,) integer
    ann_factor    : float  e.g., sqrt(252), sqrt(1560), sqrt(8760)

    Returns
    -------
    list of 3 floats [vol_calm, vol_turb, vol_crisis]
    """
    vols = []
    for k in range(3):
        mask = state_assignments == k
        if mask.sum() > 5:
            vol_k = float(np.std(returns_oos[mask]) * ann_factor)
        else:
            vol_k = np.nan
        vols.append(vol_k)
    return vols


def compute_cvar99(
    returns_oos: np.ndarray,
    state_assignments: Optional[np.ndarray] = None,
):
    """
    Compute CVaR-99 (Expected Shortfall at 99% confidence).

    When *state_assignments* is omitted (or None) the function returns a
    single ``float`` — the overall CVaR across all observations, in the
    same units as *returns_oos* (percentage points).

    When *state_assignments* is supplied it returns a ``List[float]`` with
    one CVaR per regime (K=3), converted to **basis points** by multiplying
    by 100 (since inputs are in %).

    Parameters
    ----------
    returns_oos      : np.ndarray  (T,) percentage returns
    state_assignments: np.ndarray  (T,) optional integer state labels

    Returns
    -------
    float  (overall CVaR, in %-units) when state_assignments is None,
    List[float]  (per-regime CVaR in bps) otherwise
    """
    if state_assignments is None:
        # Overall CVaR: mean of worst 1% observations (no state split)
        if len(returns_oos) < 10:
            return np.nan
        threshold = np.percentile(returns_oos, 1)
        tail = returns_oos[returns_oos <= threshold]
        return float(np.mean(tail))

    # Per-regime CVaR in basis points
    cvars: List[float] = []
    for k in range(3):
        subset = returns_oos[state_assignments == k]
        if len(subset) < 10:
            cvars.append(np.nan)
            continue
        threshold = np.percentile(subset, 1)
        tail = subset[subset <= threshold]
        cvar_k = float(np.mean(tail) * 100)  # % → bps
        cvars.append(cvar_k)
    return cvars


def acf_lag1(series: np.ndarray) -> float:
    """ACF at lag 1."""
    s = series - series.mean()
    var_s = np.var(s)
    if var_s < 1e-16:
        return 0.0
    return float(np.dot(s[1:], s[:-1]) / (len(s) * var_s))


def compute_acf_absorption(
    returns_oos: np.ndarray,
    state_assignments: np.ndarray,
    mu_params: np.ndarray,
    phi_params: np.ndarray,
    sigma2_oos: np.ndarray,
) -> Dict:
    """
    Compute ACF(squared returns) absorption by the MS-GARCH model.

    Measures reduction from unconditional ACF to max within-state ACF.

    Parameters
    ----------
    returns_oos      : np.ndarray  (T,)
    state_assignments: np.ndarray  (T,)
    mu_params        : np.ndarray  (K,)
    phi_params       : np.ndarray  (K,)
    sigma2_oos       : np.ndarray  (T, K)

    Returns
    -------
    dict  {acf_uncond, max_within_acf, reduction, acf_by_state}
    """
    acf_uncond = acf_lag1(returns_oos ** 2)

    # Compute standardised residuals by state
    T = len(returns_oos)
    acf_by_state = []
    for k in range(3):
        mask = state_assignments == k
        if mask.sum() < 10:
            acf_by_state.append(np.nan)
            continue
        t_indices = np.where(mask)[0]
        eps_k = []
        for t in t_indices:
            if t == 0:
                continue
            r_prev = returns_oos[t - 1]
            eps_t = returns_oos[t] - mu_params[k] - phi_params[k] * r_prev
            sigma_t = math.sqrt(max(sigma2_oos[t, k], 1e-8))
            eps_k.append(eps_t / sigma_t)
        if len(eps_k) > 5:
            acf_by_state.append(acf_lag1(np.array(eps_k) ** 2))
        else:
            acf_by_state.append(np.nan)

    finite_acf = [v for v in acf_by_state if np.isfinite(v)]
    max_within = float(max(finite_acf)) if finite_acf else np.nan
    reduction = (
        float((acf_uncond - max_within) / max(abs(acf_uncond), 1e-8))
        if np.isfinite(max_within) else np.nan
    )

    return {
        # canonical keys (used by tests)
        "acf_unconditional": float(acf_uncond),
        "max_within_state_acf": max_within,
        "reduction_pct": reduction,
        # legacy aliases (used by experiment scripts)
        "acf_uncond": float(acf_uncond),
        "max_within_acf": max_within,
        "reduction": reduction,
        "acf_by_state": [float(v) if np.isfinite(v) else None for v in acf_by_state],
    }


def compute_empirical_transition_matrix(
    state_assignments: np.ndarray,
    K: int = 3,
) -> np.ndarray:
    """
    Compute empirical transition frequency matrix from state sequence.

    Parameters
    ----------
    state_assignments : np.ndarray  (T,) integer state labels
    K                 : int

    Returns
    -------
    np.ndarray  (K, K) row-normalised empirical transition matrix
    """
    P_emp = np.zeros((K, K))
    for i in range(K):
        from_i = state_assignments[:-1] == i
        total_i = from_i.sum()
        for j in range(K):
            trans_ij = ((state_assignments[:-1] == i) & (state_assignments[1:] == j)).sum()
            P_emp[i, j] = trans_ij / max(total_i, 1)
    return P_emp


def compute_shannon_entropy(xi_filtered: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Shannon entropy and normalised entropy for each time step.

    H_t = -sum_k pi_k * log(pi_k)
    H_tilde_t = H_t / log(K)

    Parameters
    ----------
    xi_filtered : np.ndarray  (T, K)

    Returns
    -------
    (H, H_tilde)  both shape (T,)
    """
    K = xi_filtered.shape[1]
    pi_safe = np.clip(xi_filtered, 1e-300, 1.0)
    H = -np.sum(pi_safe * np.log(pi_safe), axis=1)
    H_tilde = H / math.log(K)
    return H, H_tilde


def compute_expected_dwell_times(P_matrix: np.ndarray) -> List[float]:
    """
    Expected dwell times from transition matrix diagonal.

    dwell_k = 1 / (1 - P[k,k])

    Parameters
    ----------
    P_matrix : np.ndarray  (K, K)

    Returns
    -------
    list of K floats
    """
    K = P_matrix.shape[0]
    return [float(1.0 / max(1.0 - P_matrix[k, k], 1e-8)) for k in range(K)]


# Alias — test suite uses compute_acf_lag1 name
compute_acf_lag1 = acf_lag1
