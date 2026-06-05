"""Utility functions for the EUR/USD MS-GARCH project."""

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalar and array types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data: Dict, filepath: str) -> None:
    """Save dict to JSON, handling numpy types."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, cls=_NumpyEncoder, indent=2)


def load_json(filepath: str) -> Dict:
    """Load JSON file."""
    with open(filepath) as f:
        return json.load(f)


def forward_fill_to_index(
    series: pd.Series, target_index: pd.DatetimeIndex
) -> pd.Series:
    """Forward-fill a pd.Series to a new DatetimeIndex."""
    combined = series.reindex(target_index.union(series.index)).ffill()
    return combined.reindex(target_index)


def compute_annualisation_factor(frequency: str) -> float:
    """
    Return square-root annualisation factor for a given bar frequency.

    Parameters
    ----------
    frequency : str  '1D', '4H', or '1H'

    Returns
    -------
    float
    """
    mapping = {
        "1D": math.sqrt(252),
        "4H": math.sqrt(1560),
        "1H": math.sqrt(8760),
    }
    if frequency not in mapping:
        raise ValueError(f"Unknown frequency '{frequency}'. Use '1D', '4H', or '1H'.")
    return mapping[frequency]


def validate_no_nan(series_or_array: Any, name: str = "") -> None:
    """Assert that no NaN values are present."""
    if isinstance(series_or_array, pd.Series):
        n_nan = series_or_array.isna().sum()
    else:
        n_nan = np.isnan(np.asarray(series_or_array, dtype=float)).sum()
    assert n_nan == 0, f"NaN values found in '{name}': {n_nan} NaNs"


def compute_smoothed_ms_vol(
    xi_filtered: np.ndarray,
    sigma2: np.ndarray,
    span: int = 24,
) -> np.ndarray:
    """
    Compute probability-weighted conditional volatility (EWMA smoothed).

    sigma_hat_MS_t = sum_k xi_t[k] * sqrt(sigma2[t, k])

    Parameters
    ----------
    xi_filtered : np.ndarray  (T, K)
    sigma2      : np.ndarray  (T, K)
    span        : int  EWMA span

    Returns
    -------
    np.ndarray  shape (T,)
    """
    sigma_k = np.sqrt(np.clip(sigma2, 1e-8, None))  # (T, K)
    sigma_hat = np.sum(xi_filtered * sigma_k, axis=1)  # (T,)
    smoothed = pd.Series(sigma_hat).ewm(span=span, adjust=False).mean().values
    return smoothed


def format_transition_matrix(
    P: np.ndarray,
    state_names: Optional[list] = None,
) -> str:
    """Return formatted string of transition matrix."""
    if state_names is None:
        state_names = [f"S{k}" for k in range(P.shape[0])]
    header = "\t" + "\t".join(state_names)
    rows = [header]
    for i, name in enumerate(state_names):
        row = name + "\t" + "\t".join(f"{P[i, j]:.4f}" for j in range(P.shape[1]))
        rows.append(row)
    return "\n".join(rows)
