"""
src/moe.py — public alias module for src/moe_routing.py.

Re-exports the complete public API of moe_routing so that both
``from src.moe import ...`` and ``from src.moe_routing import ...`` work.
"""

from src.moe_routing import (  # noqa: F401
    get_expert_state_map,
    build_joint_tensor,
    build_feature_matrix,
    train_experts,
    predict_moe,
    compute_spearman_ic,
    compute_rolling_ic,
    compute_meta_regime_attribution,
    compute_cross_scale_disagreement,
)

__all__ = [
    "get_expert_state_map",
    "build_joint_tensor",
    "build_feature_matrix",
    "train_experts",
    "predict_moe",
    "compute_spearman_ic",
    "compute_rolling_ic",
    "compute_meta_regime_attribution",
    "compute_cross_scale_disagreement",
]
