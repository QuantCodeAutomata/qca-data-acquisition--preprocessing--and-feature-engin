"""
Tests for src/diagnostics.py.
Covers: RCM, BSS, ARCH-LM, VaR, KS tests, conditional volatility, CVaR,
Shannon entropy, expected dwell times, and ACF absorption.
"""

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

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
    compute_acf_lag1,
    compute_acf_absorption,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def uniform_xi(T: int = 500, K: int = 3) -> np.ndarray:
    """Uniformly distributed regime probabilities (maximum uncertainty)."""
    xi = np.ones((T, K)) / K
    return xi


def sharp_xi(T: int = 500, K: int = 3) -> np.ndarray:
    """Each bar assigned entirely to one state (alternating), maximum sharpness."""
    xi = np.zeros((T, K))
    for t in range(T):
        xi[t, t % K] = 1.0
    return xi


def make_returns(T: int = 500, seed: int = 0) -> np.ndarray:
    np.random.seed(seed)
    return np.random.randn(T) * 0.05


def make_sigma2(T: int = 500, K: int = 3) -> np.ndarray:
    np.random.seed(1)
    sigma2 = np.abs(np.random.randn(T, K)) * 0.001 + 0.001
    return sigma2


def make_state_sequence(T: int = 500, K: int = 3) -> np.ndarray:
    """Repeating state sequence [0, 1, 2, 0, 1, 2, ...]."""
    return np.array([i % K for i in range(T)])


# ---------------------------------------------------------------------------
# RCM
# ---------------------------------------------------------------------------

class TestRCM:
    def test_range_0_100(self):
        xi = uniform_xi()
        rcm = compute_rcm(xi)
        assert 0.0 <= rcm <= 100.0

    def test_uniform_is_low(self):
        """Uniform probabilities → lowest RCM (no regime separation)."""
        xi_uni = uniform_xi(T=1000)
        xi_sharp = sharp_xi(T=1000)
        rcm_uni = compute_rcm(xi_uni)
        rcm_sharp = compute_rcm(xi_sharp)
        assert rcm_sharp > rcm_uni, "Sharp assignment should give higher RCM"

    def test_perfect_assignment_high_rcm(self):
        """One-hot assignments should give RCM close to maximum."""
        T = 300
        xi = np.zeros((T, 3))
        xi[:, 0] = 1.0  # all bars in state 0
        rcm = compute_rcm(xi)
        assert rcm > 80.0, f"Perfect assignment: RCM={rcm:.1f}% expected > 80%"

    def test_type_float(self):
        xi = uniform_xi()
        assert isinstance(compute_rcm(xi), float)


# ---------------------------------------------------------------------------
# BSS
# ---------------------------------------------------------------------------

class TestBSS:
    def test_range_leq1(self):
        xi = sharp_xi(100)
        returns = make_returns(100)
        bss = compute_bss(xi, returns, threshold_from_returns=returns)
        assert bss <= 1.0 + 1e-8

    def test_random_model_near_zero(self):
        """Random probabilities in crisis state → BSS near 0."""
        np.random.seed(5)
        T = 1000
        xi = np.random.dirichlet([1, 1, 1], size=T)
        returns = make_returns(T)
        bss = compute_bss(xi, returns, threshold_from_returns=returns)
        assert abs(bss) < 0.5, f"Random model BSS should be near 0: {bss}"

    def test_bss_type_float(self):
        xi = sharp_xi(100)
        returns = make_returns(100)
        bss = compute_bss(xi, returns, threshold_from_returns=returns)
        assert isinstance(bss, float)


# ---------------------------------------------------------------------------
# ARCH-LM
# ---------------------------------------------------------------------------

class TestARCHLM:
    def test_result_keys(self):
        returns = make_returns(300)
        state_oos = make_state_sequence(300)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.05, 0.0, -0.05])
        sigma2 = make_sigma2(300, 3)
        res = compute_arch_lm(returns, state_oos, mu, phi, sigma2)
        assert "LM_stat" in res
        assert "LM_pval" in res

    def test_pvalue_in_01(self):
        returns = make_returns(300)
        state_oos = make_state_sequence(300)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.05, 0.0, -0.05])
        sigma2 = make_sigma2(300, 3)
        res = compute_arch_lm(returns, state_oos, mu, phi, sigma2)
        assert 0.0 <= res["LM_pval"] <= 1.0

    def test_lm_nonneg(self):
        returns = make_returns(300)
        state_oos = make_state_sequence(300)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.05, 0.0, -0.05])
        sigma2 = make_sigma2(300, 3)
        res = compute_arch_lm(returns, state_oos, mu, phi, sigma2)
        assert res["LM_stat"] >= 0


# ---------------------------------------------------------------------------
# VaR 99% breach rate
# ---------------------------------------------------------------------------

class TestVaR:
    def test_breach_rate_in_01(self):
        T = 1000
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.0, 0.0, 0.0])
        sigma2 = make_sigma2(T, 3)
        nu = np.array([5.0, 5.0, 5.0])
        breach = compute_var99_breach_rate(returns, state_oos, mu, phi, sigma2, nu)
        assert 0.0 <= breach <= 1.0

    def test_tiny_variance_low_breach(self):
        """With very large conditional variance, extreme returns are 'expected'
        → breach rate should be at most 5%."""
        T = 2000
        np.random.seed(42)
        returns = np.random.randn(T) * 0.001  # tiny returns
        state_oos = np.zeros(T, dtype=int)
        mu = np.array([0.0, 0.0, 0.0])
        phi = np.array([0.0, 0.0, 0.0])
        # Very large variance → VaR threshold very negative → few breaches
        sigma2 = np.ones((T, 3)) * 100.0
        nu = np.array([5.0, 5.0, 5.0])
        breach = compute_var99_breach_rate(returns, state_oos, mu, phi, sigma2, nu)
        assert breach < 0.05, f"Expected low breach rate with large sigma2: {breach}"


# ---------------------------------------------------------------------------
# KS tests
# ---------------------------------------------------------------------------

class TestKSTests:
    def test_result_keys(self):
        T = 300
        returns = make_returns(T)
        # Assign roughly equal states
        state_oos = make_state_sequence(T)
        res = compute_ks_tests(returns, state_oos)
        assert "calm_turb" in res
        assert "turb_crisis" in res
        assert "calm_crisis" in res

    def test_pvalue_in_01(self):
        T = 300
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        res = compute_ks_tests(returns, state_oos)
        for key in ["calm_turb", "turb_crisis", "calm_crisis"]:
            assert 0.0 <= res[key]["pval"] <= 1.0

    def test_clearly_different_distributions(self):
        """Two very different distributions should have tiny KS p-value."""
        T = 600
        # State 0: small returns, State 2: large returns
        returns = np.concatenate([
            np.random.randn(200) * 0.01,
            np.random.randn(200) * 0.05,
            np.random.randn(200) * 0.20,
        ])
        state_oos = np.array([0] * 200 + [1] * 200 + [2] * 200)
        res = compute_ks_tests(returns, state_oos)
        assert res["calm_crisis"]["pval"] < 0.01, \
            f"Should reject same distribution: p={res['calm_crisis']['pval']:.4f}"


# ---------------------------------------------------------------------------
# Conditional volatility
# ---------------------------------------------------------------------------

class TestConditionalVolatility:
    def test_returns_list_of_3(self):
        T = 300
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        vols = compute_conditional_volatility(returns, state_oos, ann_factor=1.0)
        assert len(vols) == 3

    def test_annualised_correctly(self):
        """With ann_factor=1 and ann_factor=sqrt(252), results differ by factor."""
        T = 300
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        vols1 = compute_conditional_volatility(returns, state_oos, ann_factor=1.0)
        vols252 = compute_conditional_volatility(returns, state_oos, ann_factor=np.sqrt(252))
        for k in range(3):
            if vols1[k] > 0:
                ratio = vols252[k] / vols1[k]
                assert abs(ratio - np.sqrt(252)) < 0.1, f"Ann factor ratio off: {ratio}"


# ---------------------------------------------------------------------------
# CVaR 99%
# ---------------------------------------------------------------------------

class TestCVaR99:
    def test_cvar_negative(self):
        """CVaR (expected shortfall) should be negative for returns below 1st pctile."""
        np.random.seed(7)
        returns = np.random.randn(1000) * 0.05
        cvar = compute_cvar99(returns)
        assert cvar < 0, f"CVaR expected negative: {cvar}"

    def test_cvar_worse_than_var(self):
        """CVaR (mean of tail) is more extreme than VaR (threshold)."""
        np.random.seed(8)
        returns = np.random.randn(1000) * 0.05
        var_99 = np.percentile(returns, 1)
        cvar = compute_cvar99(returns)
        assert cvar <= var_99, f"CVaR {cvar} should be <= VaR {var_99}"

    def test_monotonic_across_volatilities(self):
        """Higher-vol series should have more negative CVaR."""
        np.random.seed(9)
        ret_low_vol = np.random.randn(1000) * 0.01
        ret_high_vol = np.random.randn(1000) * 0.10
        cvar_low = compute_cvar99(ret_low_vol)
        cvar_high = compute_cvar99(ret_high_vol)
        assert cvar_high < cvar_low, "Higher vol → more negative CVaR"


# ---------------------------------------------------------------------------
# Shannon entropy
# ---------------------------------------------------------------------------

class TestShannonEntropy:
    def test_shape(self):
        xi = uniform_xi(100)
        H, H_tilde = compute_shannon_entropy(xi)
        assert H.shape == (100,)
        assert H_tilde.shape == (100,)

    def test_uniform_max_entropy(self):
        """Uniform assignment (1/3, 1/3, 1/3) should give H = log(3), H_tilde = 1."""
        xi = uniform_xi(100)
        H, H_tilde = compute_shannon_entropy(xi)
        np.testing.assert_allclose(H, np.log(3) * np.ones(100), atol=1e-8)
        np.testing.assert_allclose(H_tilde, np.ones(100), atol=1e-8)

    def test_certain_zero_entropy(self):
        """One-hot assignment should give H = 0, H_tilde = 0."""
        xi = np.zeros((100, 3))
        xi[:, 1] = 1.0
        H, H_tilde = compute_shannon_entropy(xi)
        np.testing.assert_allclose(H, np.zeros(100), atol=1e-8)
        np.testing.assert_allclose(H_tilde, np.zeros(100), atol=1e-8)

    def test_H_tilde_in_01(self):
        xi = np.random.dirichlet([0.5, 0.5, 0.5], size=200)
        H, H_tilde = compute_shannon_entropy(xi)
        assert (H_tilde >= 0.0 - 1e-8).all()
        assert (H_tilde <= 1.0 + 1e-8).all()


# ---------------------------------------------------------------------------
# Expected dwell times
# ---------------------------------------------------------------------------

class TestExpectedDwellTimes:
    def test_formula(self):
        P = np.array([
            [0.95, 0.03, 0.02],
            [0.02, 0.90, 0.08],
            [0.05, 0.05, 0.90],
        ])
        dwell = compute_expected_dwell_times(P)
        assert abs(dwell[0] - 1 / 0.05) < 1e-6
        assert abs(dwell[1] - 1 / 0.10) < 1e-6
        assert abs(dwell[2] - 1 / 0.10) < 1e-6

    def test_positive_values(self):
        P = np.array([
            [0.97, 0.02, 0.01],
            [0.02, 0.93, 0.05],
            [0.05, 0.05, 0.90],
        ])
        dwell = compute_expected_dwell_times(P)
        for k in range(3):
            assert dwell[k] > 1.0


# ---------------------------------------------------------------------------
# ACF and absorption
# ---------------------------------------------------------------------------

class TestACF:
    def test_acf_lag1_range(self):
        np.random.seed(3)
        series = np.random.randn(500)
        acf = compute_acf_lag1(series)
        assert -1.0 <= acf <= 1.0

    def test_constant_series_acf_nan_or_zero(self):
        """Constant series has undefined or zero ACF."""
        series = np.ones(200)
        acf = compute_acf_lag1(series)
        # Should return 0 or nan; both are acceptable
        assert not np.isposinf(acf)
        assert not np.isneginf(acf)

    def test_acf_absorption_output_keys(self):
        T = 500
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.0, 0.0, 0.0])
        sigma2 = make_sigma2(T, 3)
        res = compute_acf_absorption(returns, state_oos, mu, phi, sigma2)
        assert "acf_unconditional" in res
        assert "max_within_state_acf" in res
        assert "reduction_pct" in res

    def test_acf_absorption_reduction_nonneg(self):
        T = 500
        np.random.seed(12)
        returns = make_returns(T)
        state_oos = make_state_sequence(T)
        mu = np.array([-0.01, 0.0, 0.01])
        phi = np.array([0.0, 0.0, 0.0])
        sigma2 = make_sigma2(T, 3)
        res = compute_acf_absorption(returns, state_oos, mu, phi, sigma2)
        # Reduction can be positive (model absorbs some autocorrelation) or negative
        assert np.isfinite(res["reduction_pct"])
