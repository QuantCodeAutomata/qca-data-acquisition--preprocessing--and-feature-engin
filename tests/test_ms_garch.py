"""
Tests for src/ms_garch.py.
Covers: parameter encoding/decoding, Hamilton filter log-likelihood properties,
Numba JIT warmup, state sorting, and penalised objective behaviour.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ms_garch import (
    warmup_jit,
    decode_theta_static,
    encode_theta_static,
    hamilton_filter_static,
    stationary_dist,
    sort_states_by_variance,
    compute_expected_dwell_times,
    neg_penalised_loglik_static,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_simple_params(K: int = 3) -> dict:
    """Return simple well-conditioned MS-GARCH parameters for 3 states."""
    return {
        "mu": np.array([-0.01, 0.0, 0.01]),
        "phi": np.array([0.05, 0.0, -0.05]),
        "omega": np.array([0.002, 0.005, 0.015]),
        "alpha": np.array([0.05, 0.08, 0.12]),
        "beta": np.array([0.90, 0.85, 0.75]),
        "nu": np.array([6.0, 5.0, 4.5]),
        "P": np.array([
            [0.97, 0.02, 0.01],
            [0.02, 0.93, 0.05],
            [0.05, 0.05, 0.90],
        ]),
    }


def make_test_returns(T: int = 500, seed: int = 0) -> np.ndarray:
    """Return synthetic % log-returns with std ≈ 0.3 (typical EUR/USD hourly)."""
    np.random.seed(seed)
    return np.random.randn(T) * 0.3


# ---------------------------------------------------------------------------
# Parameter encoding / decoding
# ---------------------------------------------------------------------------

class TestParamEncoding:
    """encode → decode should be identity (within numerical tolerance)."""

    def test_roundtrip_omega(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        p2 = decode_theta_static(theta)
        np.testing.assert_allclose(p2["omega"], p["omega"], rtol=1e-5)

    def test_roundtrip_alpha_stationarity(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        p2 = decode_theta_static(theta)
        for k in range(3):
            assert p2["alpha"][k] + p2["beta"][k] < 1.0, \
                f"GARCH stationarity violated for state {k}"

    def test_roundtrip_nu_gt2(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        p2 = decode_theta_static(theta)
        assert (p2["nu"] > 2.0).all(), "nu <= 2 after decode"

    def test_roundtrip_P_row_stochastic(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        p2 = decode_theta_static(theta)
        row_sums = p2["P"].sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(3), atol=1e-10)

    def test_roundtrip_phi(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        p2 = decode_theta_static(theta)
        np.testing.assert_allclose(p2["phi"], p["phi"], rtol=1e-5)


# ---------------------------------------------------------------------------
# Stationary distribution
# ---------------------------------------------------------------------------

class TestStationaryDist:
    """stationary_dist should return valid probability vector."""

    def test_sums_to_one(self):
        P = make_simple_params()["P"]
        pi = stationary_dist(P)
        assert abs(pi.sum() - 1.0) < 1e-9

    def test_all_positive(self):
        P = make_simple_params()["P"]
        pi = stationary_dist(P)
        assert (pi > 0).all()

    def test_is_stationary(self):
        """pi @ P should equal pi."""
        P = make_simple_params()["P"]
        pi = stationary_dist(P)
        np.testing.assert_allclose(pi @ P, pi, atol=1e-8)

    def test_works_for_identity_like(self):
        """Almost identity matrix → stationary is approx uniform."""
        P = np.diag([0.999, 0.999, 0.999])
        P += (1 - 0.999) / 2 * (np.ones((3, 3)) - np.eye(3))
        pi = stationary_dist(P)
        np.testing.assert_allclose(pi, np.array([1/3, 1/3, 1/3]), atol=0.01)


# ---------------------------------------------------------------------------
# Hamilton filter
# ---------------------------------------------------------------------------

class TestHamiltonFilter:
    """Basic sanity tests for the Numba-JIT Hamilton filter."""

    def test_loglik_is_finite(self):
        p = make_simple_params()
        returns = make_test_returns(200)
        ll, xi, sigma2 = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert np.isfinite(ll), f"Log-lik is not finite: {ll}"

    def test_loglik_negative(self):
        """Log-likelihood of a finite sample should be negative (or very large)."""
        p = make_simple_params()
        returns = make_test_returns(200)
        ll, _, _ = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert ll < 0, f"Log-lik expected negative, got {ll}"

    def test_xi_rows_sum_to_one(self):
        p = make_simple_params()
        returns = make_test_returns(200)
        _, xi, _ = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        row_sums = xi.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(200), atol=1e-9)

    def test_xi_non_negative(self):
        p = make_simple_params()
        returns = make_test_returns(200)
        _, xi, _ = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert (xi >= 0).all(), "Negative filtered probabilities"

    def test_sigma2_positive(self):
        p = make_simple_params()
        returns = make_test_returns(200)
        _, _, sigma2 = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert (sigma2 > 0).all(), "Non-positive conditional variances"

    def test_loglik_increases_with_better_params(self):
        """Better params (centred on data mean) should give higher log-lik."""
        returns = make_test_returns(300)
        p_good = make_simple_params()
        p_bad = make_simple_params()
        p_bad["omega"] = np.array([1.0, 2.0, 5.0])  # inflated variance

        ll_good, _, _ = hamilton_filter_static(
            returns,
            p_good["P"].flatten(),
            p_good["mu"], p_good["phi"], p_good["omega"],
            p_good["alpha"], p_good["beta"], p_good["nu"],
        )
        ll_bad, _, _ = hamilton_filter_static(
            returns,
            p_bad["P"].flatten(),
            p_bad["mu"], p_bad["phi"], p_bad["omega"],
            p_bad["alpha"], p_bad["beta"], p_bad["nu"],
        )
        assert ll_good > ll_bad, "Good params should yield higher log-lik"

    def test_single_observation(self):
        p = make_simple_params()
        returns = make_test_returns(1)
        ll, xi, sigma2 = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert np.isfinite(ll)
        assert xi.shape == (1, 3)

    def test_extreme_returns_no_crash(self):
        """Extreme return values should not cause NaN/inf in filter."""
        p = make_simple_params()
        returns = np.array([10.0, -10.0, 5.0, -5.0] * 50, dtype=np.float64)
        ll, xi, sigma2 = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        assert np.isfinite(ll)


# ---------------------------------------------------------------------------
# Numba JIT warmup
# ---------------------------------------------------------------------------

class TestJITWarmup:
    def test_warmup_runs_without_error(self):
        warmup_jit()  # should not raise

    def test_warmup_twice_ok(self):
        warmup_jit()
        warmup_jit()  # second call should also be fine (cached)


# ---------------------------------------------------------------------------
# State sorting
# ---------------------------------------------------------------------------

class TestStateSorting:
    def test_ascending_variance_order(self):
        """After sorting, state 0 should have lower variance than state 2."""
        p = make_simple_params()
        returns = make_test_returns(300)
        _, xi, _ = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        p_sorted = sort_states_by_variance(p, xi, returns)
        vols = [np.var(returns[np.argmax(xi, axis=1) == k]) for k in range(3)]
        # After sorting: var(state0) <= var(state1) <= var(state2)
        # Note: sort operates on the original xi labels, but result should be sorted
        p_vols = [
            p_sorted["omega"][k] / max(1 - p_sorted["alpha"][k] - p_sorted["beta"][k], 1e-8)
            for k in range(3)
        ]
        assert p_vols[0] <= p_vols[1] <= p_vols[2], \
            f"Unconditional variances not sorted: {p_vols}"

    def test_P_still_row_stochastic(self):
        p = make_simple_params()
        returns = make_test_returns(300)
        _, xi, _ = hamilton_filter_static(
            returns,
            p["P"].flatten(),
            p["mu"], p["phi"], p["omega"], p["alpha"], p["beta"], p["nu"],
        )
        p_sorted = sort_states_by_variance(p, xi, returns)
        np.testing.assert_allclose(
            p_sorted["P"].sum(axis=1), np.ones(3), atol=1e-10
        )


# ---------------------------------------------------------------------------
# Dwell times
# ---------------------------------------------------------------------------

class TestDwellTimes:
    def test_formula_exact(self):
        """Expected dwell = 1 / (1 - p_ii)."""
        P = np.array([
            [0.97, 0.02, 0.01],
            [0.03, 0.93, 0.04],
            [0.06, 0.04, 0.90],
        ])
        dwell = compute_expected_dwell_times(P)
        expected = {0: 1 / (1 - 0.97), 1: 1 / (1 - 0.93), 2: 1 / (1 - 0.90)}
        for k in range(3):
            assert abs(dwell[k] - expected[k]) < 1e-6, \
                f"Dwell time mismatch for state {k}: {dwell[k]} vs {expected[k]}"

    def test_positive_dwell(self):
        P = make_simple_params()["P"]
        dwell = compute_expected_dwell_times(P)
        for k in range(3):
            assert dwell[k] > 0

    def test_dwell_exceeds_1(self):
        """Any non-absorbing state should have dwell > 1."""
        P = make_simple_params()["P"]
        dwell = compute_expected_dwell_times(P)
        for k in range(3):
            assert dwell[k] > 1.0


# ---------------------------------------------------------------------------
# Penalised objective
# ---------------------------------------------------------------------------

class TestPenalisedObjective:
    def test_returns_finite_value(self):
        p = make_simple_params()
        theta = encode_theta_static(p)
        returns = make_test_returns(200)
        val = neg_penalised_loglik_static(theta, returns)
        assert np.isfinite(val)

    def test_value_positive(self):
        """Negative log-lik should be positive (since log-lik < 0)."""
        p = make_simple_params()
        theta = encode_theta_static(p)
        returns = make_test_returns(200)
        val = neg_penalised_loglik_static(theta, returns)
        assert val > 0

    def test_penalises_non_stationary(self):
        """Parameters with alpha + beta > 0.999 should yield higher penalty."""
        p_ok = make_simple_params()
        p_bad = make_simple_params()
        p_bad["alpha"] = np.array([0.5, 0.5, 0.5])
        p_bad["beta"] = np.array([0.5, 0.5, 0.5])  # sum = 1.0 > 0.999

        returns = make_test_returns(200)
        val_ok = neg_penalised_loglik_static(encode_theta_static(p_ok), returns)
        val_bad = neg_penalised_loglik_static(encode_theta_static(p_bad), returns)
        assert val_bad > val_ok, \
            "Non-stationary params should yield higher penalised objective"
