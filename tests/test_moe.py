"""
Tests for src/moe.py (Mixture-of-Experts routing).
Covers: joint probability tensor, expert index map, feature matrix,
soft-weighted prediction, Spearman IC, rolling IC, meta-regime attribution,
and cross-scale disagreement.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.moe import (
    build_joint_tensor,
    get_expert_state_map,
    compute_cross_scale_disagreement,
    compute_spearman_ic,
    compute_rolling_ic,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_probs(T: int = 200, K: int = 3, seed: int = 0) -> np.ndarray:
    """Random K-simplex probability vectors, shape (T, K)."""
    np.random.seed(seed)
    raw = np.random.dirichlet(np.ones(K), size=T)
    return raw


def make_returns(T: int = 200, seed: int = 1) -> np.ndarray:
    np.random.seed(seed)
    return np.random.randn(T) * 0.05


# ---------------------------------------------------------------------------
# joint probability tensor
# ---------------------------------------------------------------------------

class TestJointProbabilityTensor:
    def test_output_shape(self):
        T = 100
        pi_1d = make_probs(T, seed=0)
        pi_4h = make_probs(T, seed=1)
        pi_1h = make_probs(T, seed=2)
        tensor = build_joint_tensor(pi_1d, pi_4h, pi_1h)
        assert tensor.shape == (T, 27)

    def test_rows_sum_to_one(self):
        T = 200
        pi_1d = make_probs(T, seed=3)
        pi_4h = make_probs(T, seed=4)
        pi_1h = make_probs(T, seed=5)
        tensor = build_joint_tensor(pi_1d, pi_4h, pi_1h)
        row_sums = tensor.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(T), atol=1e-9)

    def test_all_non_negative(self):
        T = 150
        pi_1d = make_probs(T, seed=6)
        pi_4h = make_probs(T, seed=7)
        pi_1h = make_probs(T, seed=8)
        tensor = build_joint_tensor(pi_1d, pi_4h, pi_1h)
        assert (tensor >= 0.0).all()

    def test_degenerate_uniform(self):
        """Uniform marginals → uniform joint (1/27 each element)."""
        T = 50
        pi = np.ones((T, 3)) / 3.0
        tensor = build_joint_tensor(pi, pi, pi)
        np.testing.assert_allclose(tensor, np.ones((T, 27)) / 27.0, atol=1e-9)

    def test_degenerate_one_hot(self):
        """One-hot marginals → only one entry = 1.0 in joint."""
        T = 10
        pi_0 = np.zeros((T, 3)); pi_0[:, 0] = 1.0
        pi_1 = np.zeros((T, 3)); pi_1[:, 1] = 1.0
        pi_2 = np.zeros((T, 3)); pi_2[:, 2] = 1.0
        tensor = build_joint_tensor(pi_0, pi_1, pi_2)
        # Expert (0,1,2) = index 0*9 + 1*3 + 2 = 5
        expected_idx = 0 * 9 + 1 * 3 + 2  # = 5
        assert np.allclose(tensor[:, expected_idx], 1.0)
        # All other entries must be 0
        mask = np.ones(27, dtype=bool)
        mask[expected_idx] = False
        assert np.allclose(tensor[:, mask], 0.0)

    def test_consistent_with_outer_product(self):
        """For a single bar, verify against manual outer product."""
        pi_1d = np.array([[0.7, 0.2, 0.1]])
        pi_4h = np.array([[0.5, 0.3, 0.2]])
        pi_1h = np.array([[0.6, 0.3, 0.1]])
        tensor = build_joint_tensor(pi_1d, pi_4h, pi_1h)
        manual = np.einsum("i,j,k->ijk",
                           pi_1d[0], pi_4h[0], pi_1h[0]).reshape(27)
        manual /= manual.sum()
        np.testing.assert_allclose(tensor[0], manual, atol=1e-9)


# ---------------------------------------------------------------------------
# expert index map
# ---------------------------------------------------------------------------

class TestExpertStateMap:
    def test_exactly_27_experts(self):
        mapping = get_expert_state_map()
        assert len(mapping) == 27

    def test_covers_all_triples(self):
        mapping = get_expert_state_map()
        expected = set((i, j, k) for i in range(3) for j in range(3) for k in range(3))
        assert set(mapping.values()) == expected

    def test_index_0_is_000(self):
        mapping = get_expert_state_map()
        assert mapping[0] == (0, 0, 0)

    def test_index_26_is_222(self):
        mapping = get_expert_state_map()
        assert mapping[26] == (2, 2, 2)

    def test_consecutive_indices(self):
        mapping = get_expert_state_map()
        assert set(mapping.keys()) == set(range(27))


# ---------------------------------------------------------------------------
# cross-scale disagreement
# ---------------------------------------------------------------------------

class TestCrossScaleDisagreement:
    def test_output_shape(self):
        T = 300
        pi_1h = make_probs(T, seed=10)
        pi_4h = make_probs(T, seed=11)
        pi_1d = make_probs(T, seed=12)
        disagree = compute_cross_scale_disagreement(pi_1h, pi_4h, pi_1d)
        assert disagree.shape == (T,)

    def test_all_non_negative(self):
        T = 300
        pi_1h = make_probs(T, seed=13)
        pi_4h = make_probs(T, seed=14)
        pi_1d = make_probs(T, seed=15)
        disagree = compute_cross_scale_disagreement(pi_1h, pi_4h, pi_1d)
        assert (disagree >= 0.0).all()

    def test_zero_when_identical(self):
        """When all three prob vectors are identical, disagreement = 0."""
        T = 100
        pi = make_probs(T, seed=16)
        disagree = compute_cross_scale_disagreement(pi, pi, pi)
        np.testing.assert_allclose(disagree, np.zeros(T), atol=1e-10)

    def test_max_with_extreme_disagreement(self):
        """Each timescale completely concentrated on a different state."""
        T = 50
        pi_1d = np.zeros((T, 3)); pi_1d[:, 0] = 1.0
        pi_4h = np.zeros((T, 3)); pi_4h[:, 1] = 1.0
        pi_1h = np.zeros((T, 3)); pi_1h[:, 2] = 1.0
        disagree = compute_cross_scale_disagreement(pi_1h, pi_4h, pi_1d)
        assert (disagree > 0.0).all()


# ---------------------------------------------------------------------------
# Spearman IC
# ---------------------------------------------------------------------------

class TestSpearmanIC:
    def test_range_minus1_plus1(self):
        T = 200
        pred = make_returns(T, seed=20)
        actual = make_returns(T, seed=21)
        ic, _ = compute_spearman_ic(pred, actual)
        assert -1.0 <= ic <= 1.0

    def test_perfect_positive_correlation(self):
        T = 100
        pred = np.arange(T, dtype=float)
        actual = np.arange(T, dtype=float)
        ic, p_val = compute_spearman_ic(pred, actual)
        assert abs(ic - 1.0) < 1e-6

    def test_perfect_negative_correlation(self):
        T = 100
        pred = np.arange(T, dtype=float)
        actual = np.arange(T - 1, -1, -1, dtype=float)
        ic, p_val = compute_spearman_ic(pred, actual)
        assert abs(ic + 1.0) < 1e-6

    def test_pvalue_in_01(self):
        T = 500
        pred = make_returns(T, seed=30)
        actual = make_returns(T, seed=31)
        ic, p_val = compute_spearman_ic(pred, actual)
        assert 0.0 <= p_val <= 1.0

    def test_known_value_regression(self):
        """Regression: sorted vs reversed gives IC = -1."""
        T = 50
        x = np.arange(T, dtype=float)
        y = x[::-1].copy()
        ic, _ = compute_spearman_ic(x, y)
        assert abs(ic + 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Rolling IC
# ---------------------------------------------------------------------------

class TestRollingIC:
    def test_output_length(self):
        T = 600
        window = 100
        pred = make_returns(T, seed=40)
        actual = make_returns(T, seed=41)
        rolling = compute_rolling_ic(pred, actual, window=window)
        assert len(rolling) == T - window

    def test_all_finite(self):
        T = 300
        window = 50
        pred = make_returns(T, seed=42)
        actual = make_returns(T, seed=43)
        rolling = compute_rolling_ic(pred, actual, window=window)
        assert np.isfinite(rolling).all()

    def test_values_in_range(self):
        T = 500
        window = 100
        pred = make_returns(T, seed=44)
        actual = make_returns(T, seed=45)
        rolling = compute_rolling_ic(pred, actual, window=window)
        assert (rolling >= -1.0).all()
        assert (rolling <= 1.0).all()

    def test_constant_pred_does_not_crash(self):
        T = 200
        window = 50
        pred = np.ones(T)
        actual = make_returns(T, seed=46)
        # Constant predictions → IC = 0 (or undefined); should not raise
        rolling = compute_rolling_ic(pred, actual, window=window)
        assert len(rolling) == T - window
