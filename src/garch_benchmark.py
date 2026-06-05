"""
GARCH(1,1) Benchmark Estimation and Diebold-Mariano Test.
Implements exp_5: GARCH estimation, OOS forecasts, DM test, RMSE/IC comparison.
"""

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats
import statsmodels.api as sm
from arch import arch_model


def estimate_garch11(returns_train: np.ndarray) -> Dict:
    """
    Estimate GARCH(1,1) with Gaussian innovations via arch library.

    Parameters
    ----------
    returns_train : np.ndarray  training percentage log returns

    Returns
    -------
    dict  with keys: omega, alpha, beta, mu, persistence, loglik, AIC, res_object
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(
            returns_train,
            vol="Garch",
            p=1,
            q=1,
            dist="Normal",
            mean="Constant",
        )
        res = am.fit(disp="off", options={"ftol": 1e-9, "maxiter": 2000})

    omega = float(res.params["omega"])
    alpha = float(res.params["alpha[1]"])
    beta = float(res.params["beta[1]"])
    mu = float(res.params["Const"])
    persistence = alpha + beta
    loglik = float(res.loglikelihood)
    aic = float(res.aic)

    return {
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "mu": mu,
        "persistence": persistence,
        "loglik": loglik,
        "AIC": aic,
        "res_object": res,
    }


def forecast_garch_oos(
    res_garch: Dict,
    returns_oos: np.ndarray,
    returns_train: np.ndarray,
) -> np.ndarray:
    """
    Generate recursive one-step-ahead GARCH(1,1) conditional volatility for OOS.

    Initialises from the last training conditional variance.

    Parameters
    ----------
    res_garch    : dict  output from estimate_garch11
    returns_oos  : np.ndarray  OOS returns
    returns_train: np.ndarray  training returns (to get last variance state)

    Returns
    -------
    np.ndarray  conditional std dev (vol) for each OOS bar, shape (T_oos,)
    """
    omega = res_garch["omega"]
    alpha = res_garch["alpha"]
    beta_ = res_garch["beta"]
    mu = res_garch["mu"]

    arch_res = res_garch["res_object"]
    cond_var_train = arch_res.conditional_volatility ** 2
    resid_train = arch_res.resid

    last_var = float(cond_var_train.iloc[-1])
    last_eps2 = float(resid_train.iloc[-1] ** 2)

    T_oos = len(returns_oos)
    sigma2_oos = np.zeros(T_oos)

    # First OOS variance based on last training bar
    sigma2_oos[0] = omega + alpha * last_eps2 + beta_ * last_var

    for t in range(1, T_oos):
        eps_t = returns_oos[t - 1] - mu
        sigma2_oos[t] = omega + alpha * eps_t ** 2 + beta_ * sigma2_oos[t - 1]
        sigma2_oos[t] = max(sigma2_oos[t], 1e-8)

    return np.sqrt(sigma2_oos)


def forecast_garch11(
    garch_params: Dict,
    returns_train: np.ndarray,
    returns_oos: np.ndarray,
) -> np.ndarray:
    """
    Convenience wrapper for recursive GARCH(1,1) OOS forecast.

    Matches the call signature used in exp_5:
    ``forecast_garch11(garch_params, ret_1h_train, ret_1h_oos)``

    Parameters
    ----------
    garch_params  : dict  output from estimate_garch11
    returns_train : np.ndarray  training returns
    returns_oos   : np.ndarray  OOS returns

    Returns
    -------
    np.ndarray  conditional vol (std dev) for each OOS bar
    """
    return forecast_garch_oos(garch_params, returns_oos, returns_train)


def compute_rmse(forecast: np.ndarray, target: np.ndarray) -> float:
    """
    Root Mean Squared Error between forecast and target.

    Parameters
    ----------
    forecast : np.ndarray
    target   : np.ndarray

    Returns
    -------
    float
    """
    return float(np.sqrt(np.mean((forecast - target) ** 2)))


def compute_spearman_ic(forecast: np.ndarray, target: np.ndarray) -> float:
    """
    Spearman rank correlation (Information Coefficient) between forecast and target.

    Parameters
    ----------
    forecast : np.ndarray
    target   : np.ndarray

    Returns
    -------
    float
    """
    from scipy.stats import spearmanr
    return float(spearmanr(forecast, target)[0])


def compute_hourly_rv(
    returns_1min: pd.Series,
    index_1h: pd.DatetimeIndex,
) -> pd.Series:
    """
    Compute hourly realised volatility: RV_t = sqrt(sum(r^2) within hour t).

    Parameters
    ----------
    returns_1min : pd.Series  1-minute percentage log returns
    index_1h     : pd.DatetimeIndex  hourly index to align to

    Returns
    -------
    pd.Series  RV indexed at index_1h
    """
    rv = returns_1min.resample("1h", closed="right", label="right").apply(
        lambda x: np.sqrt(np.sum(x.values ** 2))
    )
    rv = rv[rv.index.dayofweek < 5]
    rv = rv.reindex(index_1h).ffill().fillna(0.0)
    return rv


def apply_ewma_smoothing(series: np.ndarray, span: int = 24) -> np.ndarray:
    """
    Apply EWMA smoothing with adjust=False (recursive formula).

    Parameters
    ----------
    series : np.ndarray
    span   : int  EWMA span (default 24)

    Returns
    -------
    np.ndarray
    """
    return pd.Series(series).ewm(span=span, adjust=False).mean().values


def diebold_mariano_test(
    sigma_ms: np.ndarray,
    sigma_garch: np.ndarray,
    rv_proxy: np.ndarray,
) -> Dict:
    """
    Diebold-Mariano test of equal predictive accuracy (GARCH vs MS-GARCH).

    Loss differential: d_t = (sigma_garch - RV)^2 - (sigma_ms - RV)^2
    Positive d_t → GARCH has larger error.
    HAC standard error estimated via statsmodels OLS with Newey-West covariance.

    Parameters
    ----------
    sigma_ms    : np.ndarray  smoothed MS-GARCH vol forecast
    sigma_garch : np.ndarray  smoothed GARCH vol forecast
    rv_proxy    : np.ndarray  smoothed realised volatility proxy

    Returns
    -------
    dict  DM_stat, p_value_two_sided, p_value_one_sided, d_bar, SE_d,
          bandwidth, n_obs
    """
    d_t = (sigma_garch - rv_proxy) ** 2 - (sigma_ms - rv_proxy) ** 2
    T = len(d_t)

    # Newey-West bandwidth (Andrews 1991 rule of thumb)
    bw = max(1, int(np.floor(4 * (T / 100) ** (2 / 9))))

    model = sm.OLS(d_t, np.ones(T))
    res_ols = model.fit(
        cov_type="HAC",
        cov_kwds={"maxlags": bw, "use_correction": True},
    )

    dm_stat = float(res_ols.tvalues[0])
    p_two = float(res_ols.pvalues[0])
    p_one = float(1.0 - scipy.stats.norm.cdf(dm_stat))  # one-sided: H1 MS better

    return {
        "DM_stat": dm_stat,
        "p_value": p_two,           # alias for two-sided p-value (used in exp_5)
        "p_value_two_sided": p_two,
        "p_value_one_sided": p_one,
        "d_bar": float(d_t.mean()),
        "SE_d": float(np.sqrt(res_ols.cov_params()[0, 0])),
        "bandwidth": bw,
        "n_obs": T,
    }


def compute_comparison_metrics(
    sigma_ms: np.ndarray,
    sigma_garch: np.ndarray,
    rv_proxy: np.ndarray,
) -> Dict:
    """
    Compute RMSE, Spearman IC, and mean error for both vol forecasts.

    Parameters
    ----------
    sigma_ms    : np.ndarray
    sigma_garch : np.ndarray
    rv_proxy    : np.ndarray

    Returns
    -------
    dict  RMSE_MS, RMSE_GARCH, IC_MS, IC_GARCH, ME_MS, ME_GARCH
    """
    from scipy.stats import spearmanr

    rmse_ms = float(np.sqrt(np.mean((sigma_ms - rv_proxy) ** 2)))
    rmse_garch = float(np.sqrt(np.mean((sigma_garch - rv_proxy) ** 2)))
    ic_ms = float(spearmanr(sigma_ms, rv_proxy)[0])
    ic_garch = float(spearmanr(sigma_garch, rv_proxy)[0])
    me_ms = float(np.mean(sigma_ms - rv_proxy))
    me_garch = float(np.mean(sigma_garch - rv_proxy))

    return {
        "RMSE_MS": rmse_ms,
        "RMSE_GARCH": rmse_garch,
        "IC_MS": ic_ms,
        "IC_GARCH": ic_garch,
        "ME_MS": me_ms,
        "ME_GARCH": me_garch,
    }
