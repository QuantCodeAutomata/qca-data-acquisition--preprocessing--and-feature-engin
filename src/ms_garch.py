"""
MS-GARCH Model Implementation: Hamilton filter (Numba JIT), static and TVTP
variants, penalised MLE via L-BFGS-B, state sorting.

References:
  Haas et al. (2004) – parallel GARCH specification
  Filardo (1994)     – time-varying transition probabilities
"""

import math
import warnings
from typing import Dict, Tuple, Optional

import numba
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t


# ---------------------------------------------------------------------------
# Utility: parameter transformations (plain Python, not JIT)
# ---------------------------------------------------------------------------

def sigmoid(x: np.ndarray) -> np.ndarray:
    """Element-wise sigmoid function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def logit(x: np.ndarray) -> np.ndarray:
    """Element-wise logit function."""
    x_safe = np.clip(x, 1e-8, 1 - 1e-8)
    return np.log(x_safe / (1.0 - x_safe))


def softmax_rows(A: np.ndarray) -> np.ndarray:
    """Row-wise softmax of a (K, K) matrix → row-stochastic transition matrix."""
    A_shifted = A - A.max(axis=1, keepdims=True)
    E = np.exp(A_shifted)
    return E / E.sum(axis=1, keepdims=True)


def stationary_dist(P: np.ndarray) -> np.ndarray:
    """
    Compute the stationary distribution of transition matrix P.

    Parameters
    ----------
    P : np.ndarray  (K, K) row-stochastic matrix

    Returns
    -------
    np.ndarray  shape (K,), stationary distribution
    """
    K = P.shape[0]
    try:
        vals, vecs = np.linalg.eig(P.T)
        close_to_one = np.isclose(vals, 1.0, atol=1e-6)
        if not close_to_one.any():
            return np.ones(K) / K
        idx = np.where(close_to_one)[0][0]
        stat = np.real(vecs[:, idx])
        stat = np.abs(stat)
        return stat / stat.sum()
    except Exception:
        return np.ones(K) / K


def decode_theta_static(theta: np.ndarray, K: int = 3) -> Dict:
    """
    Decode 27-element unconstrained parameter vector into model parameters.

    Layout
    ------
    [0:3]   mu        – AR(1) intercepts
    [3:6]   phi_raw   – tanh-transformed AR coefficients (→ phi)
    [6:9]   log_omega – log GARCH baseline variances
    [9:12]  logit_a   – logit-transformed ARCH params
    [12:15] logit_b   – logit-transformed GARCH params
    [15:18] log_nu    – log(nu - 2.01)
    [18:27] A_flat    – log-ratio transition matrix (3×3)
    """
    assert len(theta) >= 27, f"Need ≥27 params, got {len(theta)}"

    mu = theta[0:K].copy()
    phi = np.tanh(theta[K: 2 * K]) * 0.999

    omega = np.exp(np.clip(theta[2 * K: 3 * K], -20, 10))

    alpha_raw = sigmoid(theta[3 * K: 4 * K]) * 0.999
    # beta constrained so alpha + beta < 0.999
    beta_raw = sigmoid(theta[4 * K: 5 * K]) * np.clip(0.999 - alpha_raw, 1e-6, 0.999)
    alpha = alpha_raw
    beta = beta_raw

    nu = 2.01 + np.exp(np.clip(theta[5 * K: 6 * K], -5, 5))

    A_matrix = theta[6 * K: 6 * K + K * K].reshape(K, K)
    P = softmax_rows(A_matrix)

    return {
        "mu": mu,
        "phi": phi,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "nu": nu,
        "A_matrix": A_matrix,
        "P": P,
        "K": K,
    }


# ---------------------------------------------------------------------------
# Numba JIT Hamilton filters
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def hamilton_filter_static(
    returns: np.ndarray,
    P_flat: np.ndarray,
    mu: np.ndarray,
    phi: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    nu: np.ndarray,
) -> Tuple:
    """
    Numba-JIT Hamilton filter with log-sum-exp stabilisation.

    Haas (2004) parallel GARCH: each state maintains its own variance path,
    updated with that state's AR(1) residual.

    Parameters
    ----------
    returns : float64 array (T,)
    P_flat  : float64 array (K*K,) row-stochastic transition matrix flattened
    mu, phi, omega, alpha, beta, nu : float64 arrays (K,)

    Returns
    -------
    (log_lik, xi_filtered, sigma2)
    """
    K = 3
    T = len(returns)
    P = P_flat.reshape(K, K)

    xi_filtered = np.zeros((T, K))
    sigma2 = np.zeros((T, K))
    log_lik = 0.0

    # Initialise variance at unconditional level
    for k in range(K):
        denom = max(1.0 - alpha[k] - beta[k], 1e-8)
        sigma2[0, k] = omega[k] / denom

    # Uniform initialisation
    xi_prev = np.empty(K)
    for k in range(K):
        xi_prev[k] = 1.0 / K

    for t in range(T):
        r_prev = returns[t - 1] if t > 0 else 0.0

        # AR(1) residuals (state-specific mean)
        eps = np.empty(K)
        for k in range(K):
            eps[k] = returns[t] - mu[k] - phi[k] * r_prev

        # Prediction step: xi_pred[j] = sum_i P[i,j] * xi_prev[i]
        xi_pred = np.zeros(K)
        for j in range(K):
            for i in range(K):
                xi_pred[j] += P[i, j] * xi_prev[i]

        # Student-t log-densities
        log_f = np.empty(K)
        for k in range(K):
            s2 = max(sigma2[t, k], 1e-8)
            s = math.sqrt(s2)
            nu_k = nu[k]
            log_f[k] = (
                math.lgamma((nu_k + 1.0) / 2.0)
                - math.lgamma(nu_k / 2.0)
                - 0.5 * math.log(math.pi * (nu_k - 2.0))
                - math.log(s)
                - 0.5 * (nu_k + 1.0) * math.log(1.0 + eps[k] ** 2 / (s2 * (nu_k - 2.0)))
            )

        # Log-sum-exp
        max_lf = log_f[0]
        for k in range(1, K):
            if log_f[k] > max_lf:
                max_lf = log_f[k]

        joint = np.empty(K)
        sum_joint = 0.0
        for k in range(K):
            joint[k] = math.exp(log_f[k] - max_lf) * xi_pred[k]
            sum_joint += joint[k]

        log_lik += max_lf + math.log(max(sum_joint, 1e-300))

        inv_sum = 1.0 / max(sum_joint, 1e-300)
        for k in range(K):
            xi_filtered[t, k] = joint[k] * inv_sum
        xi_prev = xi_filtered[t].copy()

        # Haas (2004) parallel GARCH update
        if t + 1 < T:
            for k in range(K):
                sigma2[t + 1, k] = max(
                    omega[k] + alpha[k] * eps[k] ** 2 + beta[k] * sigma2[t, k],
                    1e-8,
                )

    return log_lik, xi_filtered, sigma2


@numba.njit(cache=True)
def hamilton_filter_tvtp(
    returns: np.ndarray,
    A_flat: np.ndarray,
    gamma_flat: np.ndarray,
    z_driver: np.ndarray,
    mu: np.ndarray,
    phi: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    nu: np.ndarray,
) -> Tuple:
    """
    Numba-JIT Hamilton filter with time-varying transition probabilities.

    Filardo (1994): P_t[i, j] = softmax(A[i,j] + gamma[i,j] * z_t)

    Parameters
    ----------
    returns   : float64 (T,)
    A_flat    : float64 (K*K,)  baseline log-ratio params
    gamma_flat: float64 (K*K,)  stress-driver sensitivity
    z_driver  : float64 (T,)    TVTP driver (already lagged 1 period)
    mu, phi, omega, alpha, beta, nu : float64 (K,)

    Returns
    -------
    (log_lik, xi_filtered, sigma2)
    """
    K = 3
    T = len(returns)
    A = A_flat.reshape(K, K)
    gamma = gamma_flat.reshape(K, K)

    xi_filtered = np.zeros((T, K))
    sigma2 = np.zeros((T, K))
    log_lik = 0.0

    for k in range(K):
        denom = max(1.0 - alpha[k] - beta[k], 1e-8)
        sigma2[0, k] = omega[k] / denom

    xi_prev = np.empty(K)
    for k in range(K):
        xi_prev[k] = 1.0 / K

    for t in range(T):
        z_t = z_driver[t]

        # Time-varying P_t: softmax per row
        P_t = np.zeros((K, K))
        for i in range(K):
            logit_row = np.empty(K)
            for j in range(K):
                logit_row[j] = A[i, j] + gamma[i, j] * z_t
            max_l = logit_row[0]
            for j in range(1, K):
                if logit_row[j] > max_l:
                    max_l = logit_row[j]
            row_sum = 0.0
            for j in range(K):
                P_t[i, j] = math.exp(logit_row[j] - max_l)
                row_sum += P_t[i, j]
            for j in range(K):
                P_t[i, j] /= row_sum

        # Prediction step
        xi_pred = np.zeros(K)
        for j in range(K):
            for i in range(K):
                xi_pred[j] += P_t[i, j] * xi_prev[i]

        r_prev = returns[t - 1] if t > 0 else 0.0
        eps = np.empty(K)
        for k in range(K):
            eps[k] = returns[t] - mu[k] - phi[k] * r_prev

        log_f = np.empty(K)
        for k in range(K):
            s2 = max(sigma2[t, k], 1e-8)
            s = math.sqrt(s2)
            nu_k = nu[k]
            log_f[k] = (
                math.lgamma((nu_k + 1.0) / 2.0)
                - math.lgamma(nu_k / 2.0)
                - 0.5 * math.log(math.pi * (nu_k - 2.0))
                - math.log(s)
                - 0.5 * (nu_k + 1.0) * math.log(1.0 + eps[k] ** 2 / (s2 * (nu_k - 2.0)))
            )

        max_lf = log_f[0]
        for k in range(1, K):
            if log_f[k] > max_lf:
                max_lf = log_f[k]

        joint = np.empty(K)
        sum_joint = 0.0
        for k in range(K):
            joint[k] = math.exp(log_f[k] - max_lf) * xi_pred[k]
            sum_joint += joint[k]

        log_lik += max_lf + math.log(max(sum_joint, 1e-300))

        inv_sum = 1.0 / max(sum_joint, 1e-300)
        for k in range(K):
            xi_filtered[t, k] = joint[k] * inv_sum
        xi_prev = xi_filtered[t].copy()

        if t + 1 < T:
            for k in range(K):
                sigma2[t + 1, k] = max(
                    omega[k] + alpha[k] * eps[k] ** 2 + beta[k] * sigma2[t, k],
                    1e-8,
                )

    return log_lik, xi_filtered, sigma2


# ---------------------------------------------------------------------------
# Objective functions (penalised MLE)
# ---------------------------------------------------------------------------

def penalized_neg_loglik_static(theta: np.ndarray, returns: np.ndarray) -> float:
    """Penalised negative log-likelihood for static MS-GARCH."""
    try:
        p = decode_theta_static(theta)
        ll, _, _ = hamilton_filter_static(
            returns.astype(np.float64),
            p["P"].flatten().astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )
        if not np.isfinite(ll):
            return 1e10

        P = p["P"]
        pen = 0.0
        lam = [5.0, 2.0, 0.5]
        for k in range(3):
            pen += lam[k] * (-math.log(max(P[k, k], 1e-8)))
        # Ordering penalty (want P[0,0] > P[1,1] > P[2,2])
        for k in range(2):
            violation = max(0.0, P[k + 1, k + 1] - P[k, k])
            pen += 10.0 * violation ** 2
        # Stationarity
        for k in range(3):
            violation = max(0.0, p["alpha"][k] + p["beta"][k] - 0.999)
            pen += 100.0 * violation ** 2

        return -ll + pen
    except Exception:
        return 1e10


def penalized_neg_loglik_tvtp(
    theta: np.ndarray, returns: np.ndarray, z_driver: np.ndarray
) -> float:
    """Penalised negative log-likelihood for TVTP MS-GARCH (36 params)."""
    try:
        p = decode_theta_static(theta[:27])
        gamma_flat = theta[27:36].astype(np.float64)

        ll, _, _ = hamilton_filter_tvtp(
            returns.astype(np.float64),
            p["A_matrix"].flatten().astype(np.float64),
            gamma_flat,
            z_driver.astype(np.float64),
            p["mu"].astype(np.float64),
            p["phi"].astype(np.float64),
            p["omega"].astype(np.float64),
            p["alpha"].astype(np.float64),
            p["beta"].astype(np.float64),
            p["nu"].astype(np.float64),
        )
        if not np.isfinite(ll):
            return 1e10

        P = p["P"]
        pen = 0.0
        lam = [5.0, 2.0, 0.5]
        for k in range(3):
            pen += lam[k] * (-math.log(max(P[k, k], 1e-8)))
        for k in range(2):
            violation = max(0.0, P[k + 1, k + 1] - P[k, k])
            pen += 10.0 * violation ** 2
        for k in range(3):
            violation = max(0.0, p["alpha"][k] + p["beta"][k] - 0.999)
            pen += 100.0 * violation ** 2

        return -ll + pen
    except Exception:
        return 1e10


# ---------------------------------------------------------------------------
# Estimation wrappers
# ---------------------------------------------------------------------------

def _make_initial_theta(returns: np.ndarray, seed: int = 0) -> np.ndarray:
    """Build a sensible initial parameter vector for the static model."""
    rng = np.random.default_rng(seed)
    K = 3
    var_r = float(np.var(returns))

    mu_init = rng.normal(0, 0.01, K)
    phi_init = np.arctanh(rng.uniform(-0.05, 0.05, K))
    log_omega_init = np.log(var_r * np.array([0.3, 0.7, 1.5]) + 1e-10)
    logit_alpha_init = logit(np.array([0.05, 0.08, 0.12]))
    logit_beta_init = logit(np.array([0.88, 0.85, 0.80]))
    log_nu_init = np.log(np.array([3.0, 5.0, 4.0]) - 2.01)

    # Transition matrix: sticky, diagonal-heavy
    noise = rng.normal(0, 0.1, (K, K))
    A_init = np.array([
        [3.0, -2.0, -3.0],
        [-2.0, 2.5, -2.0],
        [-3.0, -2.0, 2.0],
    ]) + noise

    theta = np.concatenate([
        mu_init, phi_init, log_omega_init,
        logit_alpha_init, logit_beta_init,
        log_nu_init, A_init.flatten(),
    ])
    return theta


def estimate_static_model(
    returns: np.ndarray,
    n_restarts: int = 3,
    seed: int = 42,
) -> Dict:
    """
    Estimate static 3-state AR(1)-MS-GARCH(1,1) via penalised L-BFGS-B.

    Parameters
    ----------
    returns    : np.ndarray  training return series (float64)
    n_restarts : int  number of random restarts
    seed       : int  base random seed

    Returns
    -------
    dict with keys: theta_best, loglik, decoded_params, AIC
    """
    returns_f = returns.astype(np.float64)
    best_val = np.inf
    best_theta = None

    for i in range(n_restarts):
        theta0 = _make_initial_theta(returns_f, seed=seed + i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(
                penalized_neg_loglik_static,
                theta0,
                args=(returns_f,),
                method="L-BFGS-B",
                options={"ftol": 1e-9, "maxiter": 2000, "maxfun": 50000},
            )
        if result.fun < best_val:
            best_val = result.fun
            best_theta = result.x.copy()

    p = decode_theta_static(best_theta)
    ll, xi_filtered, sigma2 = hamilton_filter_static(
        returns_f,
        p["P"].flatten().astype(np.float64),
        p["mu"].astype(np.float64),
        p["phi"].astype(np.float64),
        p["omega"].astype(np.float64),
        p["alpha"].astype(np.float64),
        p["beta"].astype(np.float64),
        p["nu"].astype(np.float64),
    )

    n_params = 27
    aic = 2 * n_params - 2 * ll

    return {
        "theta_best": best_theta,
        "loglik": ll,
        "decoded_params": p,
        "AIC": aic,
        "xi_filtered": xi_filtered,
        "sigma2": sigma2,
    }


def estimate_tvtp_model(
    returns: np.ndarray,
    z_driver: np.ndarray,
    theta_static_init: np.ndarray,
    n_restarts: int = 2,
    seed: int = 42,
) -> Dict:
    """
    Estimate TVTP AR(1)-MS-GARCH (36 params) via penalised L-BFGS-B.

    Parameters
    ----------
    returns            : np.ndarray  training returns
    z_driver           : np.ndarray  TVTP driver (aligned, lagged)
    theta_static_init  : np.ndarray  warm-start from static model (27 params)
    n_restarts         : int
    seed               : int

    Returns
    -------
    dict with keys: theta_best, loglik, decoded_params, AIC, gamma_matrix
    """
    returns_f = returns.astype(np.float64)
    z_f = z_driver.astype(np.float64)

    best_val = np.inf
    best_theta = None

    # Box constraints for gamma parameters
    bounds_static = [(None, None)] * 27
    bounds_gamma = [(-3.0, 3.0)] * 9

    for i in range(n_restarts):
        rng = np.random.default_rng(seed + i)
        gamma_init = rng.normal(0, 0.01, 9)
        theta0 = np.concatenate([theta_static_init, gamma_init])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = minimize(
                penalized_neg_loglik_tvtp,
                theta0,
                args=(returns_f, z_f),
                method="L-BFGS-B",
                bounds=bounds_static + bounds_gamma,
                options={"ftol": 1e-9, "maxiter": 2000, "maxfun": 50000},
            )
        if result.fun < best_val:
            best_val = result.fun
            best_theta = result.x.copy()

    p = decode_theta_static(best_theta[:27])
    gamma_matrix = best_theta[27:36].reshape(3, 3)
    ll, xi_filtered, sigma2 = hamilton_filter_tvtp(
        returns_f,
        p["A_matrix"].flatten().astype(np.float64),
        gamma_matrix.flatten().astype(np.float64),
        z_f,
        p["mu"].astype(np.float64),
        p["phi"].astype(np.float64),
        p["omega"].astype(np.float64),
        p["alpha"].astype(np.float64),
        p["beta"].astype(np.float64),
        p["nu"].astype(np.float64),
    )

    n_params = 36
    aic = 2 * n_params - 2 * ll

    return {
        "theta_best": best_theta,
        "loglik": ll,
        "decoded_params": p,
        "gamma_matrix": gamma_matrix,
        "AIC": aic,
        "xi_filtered": xi_filtered,
        "sigma2": sigma2,
    }


# ---------------------------------------------------------------------------
# State sorting (variance-based)
# ---------------------------------------------------------------------------

def sort_states_by_variance(
    decoded_params: Dict,
    xi_filtered: np.ndarray,
    returns: np.ndarray,
) -> Dict:
    """
    Relabel states in ascending empirical within-state variance order.

    Sorted: state 0 = Calm (lowest var), state 2 = Crisis (highest var).

    Parameters
    ----------
    decoded_params : dict  from decode_theta_static
    xi_filtered    : np.ndarray  (T, K) filtered state probs
    returns        : np.ndarray  (T,) return series

    Returns
    -------
    dict  sorted decoded_params (same structure)
    """
    K = 3
    p = decoded_params
    # Primary: unconditional GARCH variance omega / (1 - alpha - beta) — theoretically grounded
    # and invariant to small-sample label-switching in xi_filtered.
    uncond_var = np.array([
        float(p["omega"][k]) / max(1.0 - float(p["alpha"][k]) - float(p["beta"][k]), 1e-8)
        for k in range(K)
    ])
    sort_idx = np.argsort(uncond_var)

    new_P = p["P"][np.ix_(sort_idx, sort_idx)]

    return {
        "mu": p["mu"][sort_idx],
        "phi": p["phi"][sort_idx],
        "omega": p["omega"][sort_idx],
        "alpha": p["alpha"][sort_idx],
        "beta": p["beta"][sort_idx],
        "nu": p["nu"][sort_idx],
        "P": new_P,
        "A_matrix": p.get("A_matrix"),   # None for static models
        "K": K,
        "sort_idx": sort_idx,
    }


# ---------------------------------------------------------------------------
# OOS filter runners
# ---------------------------------------------------------------------------

def run_oos_filter_static(
    returns_oos: np.ndarray,
    decoded_params: Dict,
    last_sigma2_train: np.ndarray,
    last_xi_train: np.ndarray,
) -> Tuple:
    """
    Run OOS Hamilton filter for static model, initialised from training end-state.

    Returns
    -------
    (log_lik_oos, xi_filtered_oos, sigma2_oos)
    """
    p = decoded_params
    r_oos = returns_oos.astype(np.float64)

    # Prepend a dummy bar to carry forward last training state
    r_aug = np.concatenate([[0.0], r_oos])

    # Manually initialise by running one step then discarding
    ll, xi_all, sigma2_all = hamilton_filter_static(
        r_aug,
        p["P"].flatten().astype(np.float64),
        p["mu"].astype(np.float64),
        p["phi"].astype(np.float64),
        np.array([last_sigma2_train[k] for k in range(3)], dtype=np.float64),
        p["alpha"].astype(np.float64),
        p["beta"].astype(np.float64),
        p["nu"].astype(np.float64),
    )

    return ll, xi_all[1:], sigma2_all[1:]


def run_oos_filter_tvtp(
    returns_oos: np.ndarray,
    z_oos: np.ndarray,
    decoded_params: Dict,
    gamma_matrix: np.ndarray,
    last_sigma2_train: np.ndarray,
    last_xi_train: np.ndarray,
) -> Tuple:
    """
    Run OOS Hamilton filter for TVTP model.

    Returns
    -------
    (log_lik_oos, xi_filtered_oos, sigma2_oos)
    """
    p = decoded_params
    r_oos = returns_oos.astype(np.float64)
    z_aug = np.concatenate([[0.0], z_oos.astype(np.float64)])
    r_aug = np.concatenate([[0.0], r_oos])

    ll, xi_all, sigma2_all = hamilton_filter_tvtp(
        r_aug,
        p["A_matrix"].flatten().astype(np.float64),
        gamma_matrix.flatten().astype(np.float64),
        z_aug,
        p["mu"].astype(np.float64),
        p["phi"].astype(np.float64),
        np.array([last_sigma2_train[k] for k in range(3)], dtype=np.float64),
        p["alpha"].astype(np.float64),
        p["beta"].astype(np.float64),
        p["nu"].astype(np.float64),
    )

    return ll, xi_all[1:], sigma2_all[1:]


# ---------------------------------------------------------------------------
# Encode (inverse of decode_theta_static) — Custom: no library equivalent
# ---------------------------------------------------------------------------

def encode_theta_static(params: Dict, K: int = 3) -> np.ndarray:
    """
    Encode decoded parameter dict back into the 27-element unconstrained vector.

    This is the inverse of decode_theta_static and enables round-trip testing.

    Parameters
    ----------
    params : dict  with keys mu, phi, omega, alpha, beta, nu, P (or A_matrix)
    K      : int   number of states

    Returns
    -------
    theta : np.ndarray (27,)
    """
    theta = np.zeros(6 * K + K * K)

    # mu (unconstrained)
    theta[0:K] = params["mu"]

    # phi → atanh(phi / 0.999)
    phi_clipped = np.clip(params["phi"] / 0.999, -1 + 1e-7, 1 - 1e-7)
    theta[K: 2 * K] = np.arctanh(phi_clipped)

    # omega → log(omega)
    theta[2 * K: 3 * K] = np.log(np.clip(params["omega"], 1e-15, None))

    # alpha → logit(alpha / 0.999)
    alpha = params["alpha"]
    alpha_u = np.clip(alpha / 0.999, 1e-7, 1 - 1e-7)
    theta[3 * K: 4 * K] = logit(alpha_u)

    # beta: beta = sigmoid(tb) * (0.999 - alpha)  ⟹  tb = logit(beta / (0.999 - alpha))
    beta_denom = np.clip(0.999 - alpha, 1e-6, 0.999)
    beta_u = np.clip(params["beta"] / beta_denom, 1e-7, 1 - 1e-7)
    theta[4 * K: 5 * K] = logit(beta_u)

    # nu → log(nu - 2.01)
    nu_shifted = np.clip(params["nu"] - 2.01, 1e-7, None)
    theta[5 * K: 6 * K] = np.log(nu_shifted)

    # Transition matrix A_matrix: if available use directly, otherwise log(P)
    if "A_matrix" in params:
        theta[6 * K: 6 * K + K * K] = params["A_matrix"].flatten()
    else:
        # Use row-wise log as a reasonable initialisation (softmax inverse)
        P_safe = np.clip(params["P"], 1e-10, 1.0)
        theta[6 * K: 6 * K + K * K] = np.log(P_safe).flatten()

    return theta


# ---------------------------------------------------------------------------
# Aliases for alternative naming conventions used in tests
# ---------------------------------------------------------------------------

def neg_penalised_loglik_static(theta: np.ndarray, returns: np.ndarray) -> float:
    """Alias for penalized_neg_loglik_static (British spelling variant)."""
    return penalized_neg_loglik_static(theta, returns)


def compute_expected_dwell_times(P_matrix: np.ndarray) -> Dict:
    """
    Expected dwell time for each state: E[T_k] = 1 / (1 - P[k, k]).

    Parameters
    ----------
    P_matrix : np.ndarray  (K, K) row-stochastic transition matrix

    Returns
    -------
    dict  {k: dwell_time_k}
    """
    K = P_matrix.shape[0]
    return {k: 1.0 / max(1.0 - P_matrix[k, k], 1e-10) for k in range(K)}


# ---------------------------------------------------------------------------
# JIT warmup
# ---------------------------------------------------------------------------

def warmup_jit() -> None:
    """Trigger Numba JIT compilation with small synthetic data."""
    dummy_r = np.random.randn(100).astype(np.float64)
    dummy_P = np.ones((3, 3)) / 3
    dummy_mu = np.zeros(3, dtype=np.float64)
    dummy_phi = np.zeros(3, dtype=np.float64)
    dummy_omega = np.ones(3, dtype=np.float64) * 0.01
    dummy_alpha = np.ones(3, dtype=np.float64) * 0.05
    dummy_beta = np.ones(3, dtype=np.float64) * 0.90
    dummy_nu = np.ones(3, dtype=np.float64) * 5.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            hamilton_filter_static(
                dummy_r, dummy_P.flatten(), dummy_mu, dummy_phi,
                dummy_omega, dummy_alpha, dummy_beta, dummy_nu,
            )
            hamilton_filter_tvtp(
                dummy_r, dummy_P.flatten(), np.zeros(9, dtype=np.float64),
                np.zeros(100, dtype=np.float64), dummy_mu, dummy_phi,
                dummy_omega, dummy_alpha, dummy_beta, dummy_nu,
            )
        except Exception:
            pass
