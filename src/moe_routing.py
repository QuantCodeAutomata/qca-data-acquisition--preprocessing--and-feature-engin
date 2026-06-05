"""
27-Expert Mixture-of-Experts Routing Architecture.
Implements exp_6: joint tensor routing, expert training, MoE prediction,
IC computation, meta-regime attribution.
"""

import math
import warnings
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


# Expert state mapping: idx → (i, j, k) for i,j,k ∈ {0,1,2}
_EXPERT_STATE_MAP: Dict[int, Tuple[int, int, int]] = {
    idx: combo
    for idx, combo in enumerate(product(range(3), repeat=3))
}


def get_expert_state_map() -> Dict[int, Tuple[int, int, int]]:
    """Return dict mapping expert index (0..26) to (i, j, k) state tuples."""
    return _EXPERT_STATE_MAP.copy()


def build_joint_tensor(
    pi_1d: np.ndarray,
    pi_4h: np.ndarray,
    pi_1h: np.ndarray,
) -> np.ndarray:
    """
    Build 27-dimensional joint probability routing weights via outer product.

    P_routing[t, idx(i,j,k)] = pi_1d[t,i] * pi_4h[t,j] * pi_1h[t,k]

    Parameters
    ----------
    pi_1d, pi_4h, pi_1h : np.ndarray  each shape (T, 3)

    Returns
    -------
    np.ndarray  shape (T, 27), L1-normalised per row
    """
    T = pi_1d.shape[0]
    P_tensor = np.einsum("ti,tj,tk->tijk", pi_1d, pi_4h, pi_1h)  # (T, 3, 3, 3)
    P_routing = P_tensor.reshape(T, 27)
    row_sums = P_routing.sum(axis=1, keepdims=True)
    P_routing = P_routing / np.where(row_sums > 1e-12, row_sums, 1.0)
    return P_routing


def build_feature_matrix(
    pi_1d: np.ndarray,
    pi_4h: np.ndarray,
    pi_1h: np.ndarray,
    H_1d: np.ndarray,
    H_4h: np.ndarray,
    H_1h: np.ndarray,
    returns_1h: np.ndarray,
    vix_z: np.ndarray,
    yield_z: np.ndarray,
    macro_stress: np.ndarray,
    dow_feat: np.ndarray,
    hour_feat: np.ndarray,
    sigma_ms_1d: np.ndarray,
    sigma_ms_4h: np.ndarray,
    sigma_ms_1h: np.ndarray,
) -> np.ndarray:
    """
    Build 47-feature matrix for MoE prediction (all causal, lagged 1 period).

    Feature groups
    --------------
    1.  State probs (9):      pi_1d[:,0:3], pi_4h[:,0:3], pi_1h[:,0:3]
    2.  Entropy (6):          H_1d, H_1d/log3, H_4h, H_4h/log3, H_1h, H_1h/log3
    3.  Confidence (3):       max(pi_1d), max(pi_4h), max(pi_1h)
    4.  Crisis hazard (3):    pi_1d[:,2], pi_4h[:,2], pi_1h[:,2]  (proxy)
    5.  Disagreement (1):     cross-scale std
    6.  Vol forecasts (3):    sigma_ms_1d, sigma_ms_4h, sigma_ms_1h
    7.  Mean-reversion (1):   (r - roll_mean_24h) / roll_std_24h
    8.  Momentum (8):         1h, 2h, 4h, 8h, 1d, 2d, 1w, 1m
    9.  Macro (5):            vix_z, yield_z, macro_stress, dow_feat, hour_feat
    10. Extra (8):            roll_std_24h, roll_std_168h, |r|_lag1, |r|_lag2,
                              vol_ratio, r_skew_24h, r_kurt_24h, vol_trend
    Total: 9+6+3+3+1+3+1+8+5+8 = 47

    Parameters
    ----------
    All arrays shape (T,) or (T, 3).

    Returns
    -------
    np.ndarray  shape (T, 47), NaN → 0
    """
    T = len(returns_1h)
    log3 = math.log(3)
    r = pd.Series(returns_1h)

    # Rolling statistics (causal)
    roll_24 = r.rolling(24, min_periods=1)
    roll_168 = r.rolling(168, min_periods=1)
    roll_720 = r.rolling(720, min_periods=1)

    roll_mean_24 = roll_24.mean().values
    roll_std_24 = roll_24.std().fillna(0).values.clip(min=1e-8)
    roll_std_168 = roll_168.std().fillna(0).values.clip(min=1e-8)

    # Mean-reversion signal (lag 1 so strictly causal)
    mr_signal = (returns_1h - roll_mean_24) / roll_std_24

    # Momentum signals (lag 1 for causality)
    def mom(n: int) -> np.ndarray:
        return r.rolling(n).sum().shift(1).fillna(0).values

    # Cross-scale disagreement
    stacked = np.stack([pi_1h, pi_4h, pi_1d], axis=2)  # (T, 3, 3)
    disagreement = np.std(stacked, axis=2, ddof=0).mean(axis=1)

    # Rolling skewness/kurtosis
    r_skew = roll_24.skew().fillna(0).values
    r_kurt = roll_24.kurt().fillna(0).values

    # Vol trend
    sigma_ms_1h_series = pd.Series(sigma_ms_1h)
    vol_trend = (sigma_ms_1h_series - sigma_ms_1h_series.shift(24)).fillna(0).values
    vol_trend_norm = vol_trend / (np.abs(vol_trend).mean() + 1e-8)

    # Vol ratio
    sigma_ms_1d_safe = np.clip(sigma_ms_1d, 1e-8, None)
    vol_ratio = np.clip(sigma_ms_1h / sigma_ms_1d_safe, 0, 10)

    # Assemble feature matrix
    feats = np.column_stack([
        # Group 1: State probs (9)
        pi_1d, pi_4h, pi_1h,
        # Group 2: Entropy (6)
        H_1d, H_1d / log3, H_4h, H_4h / log3, H_1h, H_1h / log3,
        # Group 3: Confidence (3)
        pi_1d.max(axis=1), pi_4h.max(axis=1), pi_1h.max(axis=1),
        # Group 4: Crisis hazard proxy (3)
        pi_1d[:, 2], pi_4h[:, 2], pi_1h[:, 2],
        # Group 5: Disagreement (1)
        disagreement,
        # Group 6: Vol forecasts (3)
        sigma_ms_1d, sigma_ms_4h, sigma_ms_1h,
        # Group 7: Mean-reversion (1)
        mr_signal,
        # Group 8: Momentum (8)
        mom(1), mom(2), mom(4), mom(8), mom(24), mom(48), mom(168), mom(720),
        # Group 9: Macro (5)
        vix_z, yield_z, macro_stress, dow_feat, hour_feat,
        # Group 10: Extra (8)
        roll_std_24, roll_std_168,
        np.abs(r.shift(1).fillna(0).values),
        np.abs(r.shift(2).fillna(0).values),
        vol_ratio, r_skew, r_kurt, vol_trend_norm,
    ])

    # Lag all features by 1 period to enforce causality
    feats_lagged = np.roll(feats, 1, axis=0)
    feats_lagged[0, :] = 0.0

    # Replace NaN with 0
    feats_lagged = np.where(np.isfinite(feats_lagged), feats_lagged, 0.0)

    assert feats_lagged.shape[1] == 47, f"Expected 47 features, got {feats_lagged.shape[1]}"
    return feats_lagged


def train_experts(
    X_train: np.ndarray,
    y_train: np.ndarray,
    P_routing_train: np.ndarray,
    min_obs: int = 1000,
) -> Tuple[Dict, Dict, object, object]:
    """
    Train 27 RidgeCV expert models with minimum-observation fallback.

    Parameters
    ----------
    X_train          : np.ndarray  (T_train, 47)
    y_train          : np.ndarray  (T_train,) target returns
    P_routing_train  : np.ndarray  (T_train, 27)
    min_obs          : int         minimum observations per expert

    Returns
    -------
    (experts_dict, scalers_dict, global_model, global_scaler)
    """
    alphas = np.logspace(-4, 4, 20)
    cv = TimeSeriesSplit(n_splits=5)

    global_scaler = StandardScaler()
    X_scaled = global_scaler.fit_transform(X_train)
    global_model = RidgeCV(alphas=alphas, cv=cv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        global_model.fit(X_scaled, y_train)

    dominant_state = np.argmax(P_routing_train, axis=1)
    experts: Dict = {}
    scalers: Dict = {}

    for idx in range(27):
        mask = dominant_state == idx
        n_obs = mask.sum()
        if n_obs >= min_obs:
            scaler = StandardScaler()
            X_exp = scaler.fit_transform(X_train[mask])
            model = RidgeCV(alphas=alphas, cv=cv)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_exp, y_train[mask])
            experts[idx] = model
            scalers[idx] = scaler
        else:
            experts[idx] = global_model
            scalers[idx] = global_scaler

    return experts, scalers, global_model, global_scaler


def predict_moe(
    X_test: np.ndarray,
    P_routing_test: np.ndarray,
    H_tilde_test: np.ndarray,
    experts: Dict,
    scalers: Dict,
    global_model: object,
    global_scaler: object,
    entropy_threshold: float = 0.85,
) -> np.ndarray:
    """
    Generate soft-weighted MoE predictions with entropy filtering.

    Parameters
    ----------
    X_test           : np.ndarray  (T_test, 47)
    P_routing_test   : np.ndarray  (T_test, 27)
    H_tilde_test     : np.ndarray  (T_test,) normalised entropy
    experts          : dict
    scalers          : dict
    global_model     : fitted RidgeCV (fallback)
    global_scaler    : fitted StandardScaler
    entropy_threshold: float  bars with H_tilde > threshold → prediction = 0

    Returns
    -------
    np.ndarray  predictions, shape (T_test,)
    """
    T_test = X_test.shape[0]
    predictions = np.zeros(T_test)

    for t in range(T_test):
        if H_tilde_test[t] > entropy_threshold:
            continue  # entropy-filtered: prediction = 0

        pred_t = 0.0
        x_t = X_test[t: t + 1]

        for idx in range(27):
            weight = P_routing_test[t, idx]
            if weight < 1e-6:
                continue
            scaler = scalers[idx]
            model = experts[idx]
            x_scaled = scaler.transform(x_t)
            pred_t += weight * float(model.predict(x_scaled)[0])

        predictions[t] = pred_t

    return predictions


def compute_spearman_ic(
    predictions: np.ndarray,
    returns_target: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute Spearman IC between predictions and next-bar returns.

    Active bars only (non-zero predictions).

    Parameters
    ----------
    predictions     : np.ndarray  (T,)
    returns_target  : np.ndarray  (T,) next-period returns

    Returns
    -------
    Tuple[float, float]  (IC, p_value)
    """
    active_mask = predictions != 0.0
    n_active = int(active_mask.sum())

    if n_active < 30:
        return (np.nan, np.nan)

    ic, _ = spearmanr(predictions[active_mask], returns_target[active_mask])
    ic = float(ic)
    T_a = n_active
    t_stat = ic * math.sqrt(T_a / max(1.0 - ic ** 2, 1e-8))
    p_val = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=T_a - 2)))
    return (ic, p_val)


def compute_spearman_ic_stats(
    predictions: np.ndarray,
    returns_target: np.ndarray,
) -> Dict:
    """
    Compute Spearman IC with full statistics dict (for experiment scripts).

    Returns
    -------
    dict  {IC, t_stat, p_value, n_active, n_total}
    """
    active_mask = predictions != 0.0
    n_active = int(active_mask.sum())
    n_total = len(predictions)

    if n_active < 30:
        return {"IC": np.nan, "t_stat": np.nan, "p_value": np.nan,
                "n_active": n_active, "n_total": n_total}

    ic, _ = spearmanr(predictions[active_mask], returns_target[active_mask])
    ic = float(ic)
    T_a = n_active
    t_stat = ic * math.sqrt(T_a / max(1.0 - ic ** 2, 1e-8))
    p_val = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=T_a - 2)))

    return {
        "IC": ic,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "n_active": n_active,
        "n_total": n_total,
    }


def compute_rolling_ic(
    predictions: np.ndarray,
    returns_target: np.ndarray,
    window: int = 500,
) -> np.ndarray:
    """
    Compute rolling Spearman IC with specified window.

    Parameters
    ----------
    predictions    : np.ndarray  (T,)
    returns_target : np.ndarray  (T,)
    window         : int

    Returns
    -------
    np.ndarray  rolling IC, shape (T - window,)
    """
    T = len(predictions)
    rolling = np.full(T - window, np.nan)

    for t in range(window, T):
        p_win = predictions[t - window: t]
        r_win = returns_target[t - window: t]
        active = p_win != 0.0
        min_obs = max(2, window // 10)
        if active.sum() >= min_obs:
            ic, _ = spearmanr(p_win[active], r_win[active])
            rolling[t - window] = float(ic)

    return rolling


def compute_meta_regime_attribution(
    predictions: np.ndarray,
    returns_target: np.ndarray,
    P_routing: np.ndarray,
) -> Dict:
    """
    Attribution of IC performance to 6 meta-regime clusters.

    Clusters defined by dominant expert state:
      Total Calm             : (0,0,0) → idx 0
      Synchronized Turbulence: (1,1,1) → idx 13
      Total Crisis           : (2,2,2) → idx 26
      Localized Micro Shock  : (0,0,2) → idx 2
      Macro Stress Divergence: (2,2,0) → idx 24
      Transitional           : all other experts

    Parameters
    ----------
    predictions    : np.ndarray  (T,)
    returns_target : np.ndarray  (T,)
    P_routing      : np.ndarray  (T, 27)

    Returns
    -------
    dict  {regime_name: {frequency, IC, n_bars}}
    """
    dominant = np.argmax(P_routing, axis=1)

    special = {0: "Total Calm", 13: "Synchronized Turbulence",
                26: "Total Crisis", 2: "Localized Micro Shock",
                24: "Macro Stress Divergence"}
    transitional_idxs = set(range(27)) - set(special.keys())

    def _ic(mask: np.ndarray) -> float:
        p_ = predictions[mask]
        r_ = returns_target[mask]
        active = p_ != 0.0
        if active.sum() < 20:
            return np.nan
        ic, _ = spearmanr(p_[active], r_[active])
        return float(ic)

    T = len(predictions)
    results = {}

    for idx, name in special.items():
        mask = dominant == idx
        n_bars = int(mask.sum())
        results[name] = {
            "frequency": float(n_bars / T),
            "IC": _ic(mask),
            "n_bars": n_bars,
        }

    # Transitional
    trans_mask = np.isin(dominant, list(transitional_idxs))
    n_trans = int(trans_mask.sum())
    results["Transitional"] = {
        "frequency": float(n_trans / T),
        "IC": _ic(trans_mask),
        "n_bars": n_trans,
    }

    return results


def compute_cross_scale_disagreement(
    pi_1h: np.ndarray,
    pi_4h: np.ndarray,
    pi_1d: np.ndarray,
) -> np.ndarray:
    """
    Cross-scale regime disagreement: average std of pi_k across timescales.

    Parameters
    ----------
    pi_1h, pi_4h, pi_1d : np.ndarray  each shape (T, 3)

    Returns
    -------
    np.ndarray  shape (T,)
    """
    stacked = np.stack([pi_1h, pi_4h, pi_1d], axis=2)  # (T, 3, 3)
    stds = np.std(stacked, axis=2, ddof=0)               # (T, 3)
    return stds.mean(axis=1)
