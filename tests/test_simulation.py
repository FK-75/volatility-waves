from __future__ import annotations

import warnings

import numpy as np
import pytest

from src.simulation.paths import (
    ai_vol_paths,
    forecast_sigma_curve,
    gbm_paths,
    percentile_bands,
    regime_paths,
    risk_metrics,
)


S0 = 500.0
MU = 0.07
SIGMA = 0.20
T = 21
N = 10_000


# ---------------------------------------------------------------------------
# Shape & initialisation
# ---------------------------------------------------------------------------

class TestShape:
    def test_gbm_shape(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N)
        assert paths.shape == (N, T + 1)

    def test_ai_vol_shape(self) -> None:
        sv = np.full(T, SIGMA)
        paths = ai_vol_paths(S0, MU, sv, n=N)
        assert paths.shape == (N, T + 1)

    def test_regime_shape(self) -> None:
        probs = np.array([0.2, 0.6, 0.2])
        paths = regime_paths(S0, probs, T=T, n=N)
        assert paths.shape == (N, T + 1)

    def test_gbm_starts_at_S0(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N)
        assert np.allclose(paths[:, 0], S0)

    def test_ai_vol_starts_at_S0(self) -> None:
        sv = np.full(T, SIGMA)
        paths = ai_vol_paths(S0, MU, sv, n=N)
        assert np.allclose(paths[:, 0], S0)

    def test_regime_starts_at_S0(self) -> None:
        probs = np.array([1 / 3, 1 / 3, 1 / 3])
        paths = regime_paths(S0, probs, T=T, n=N)
        assert np.allclose(paths[:, 0], S0)


class TestPositivePrices:
    def test_gbm_positive(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N)
        assert (paths > 0).all()

    def test_ai_vol_positive(self) -> None:
        sv = np.full(T, SIGMA)
        paths = ai_vol_paths(S0, MU, sv, n=N)
        assert (paths > 0).all()

    def test_regime_positive(self) -> None:
        probs = np.array([0.2, 0.6, 0.2])
        paths = regime_paths(S0, probs, T=T, n=N)
        assert (paths > 0).all()


# ---------------------------------------------------------------------------
# Spread / vol ordering
# ---------------------------------------------------------------------------

class TestAIVolSpread:
    def test_high_vol_wider_than_low_vol(self) -> None:
        sv_high = np.full(T, SIGMA * 2.0)
        sv_low = np.full(T, SIGMA * 0.5)

        paths_high = ai_vol_paths(S0, MU, sv_high, n=N, seed=0)
        paths_low = ai_vol_paths(S0, MU, sv_low, n=N, seed=0)

        assert paths_high[:, -1].std() > paths_low[:, -1].std()

    def test_constant_annualised_sigma_matches_gbm(self) -> None:
        sigma_curve = np.full(T, SIGMA)
        ai_paths = ai_vol_paths(S0, MU, sigma_curve, n=1_000, seed=11)
        gbm = gbm_paths(S0, MU, SIGMA, T, n=1_000, seed=11)
        np.testing.assert_allclose(ai_paths, gbm)


class TestRegimePaths:
    def test_stress_regime_wider(self) -> None:
        paths_stress = regime_paths(S0, np.array([0.0, 0.0, 1.0]), T=T, n=N, seed=7)
        paths_low_vol = regime_paths(S0, np.array([1.0, 0.0, 0.0]), T=T, n=N, seed=7)
        assert paths_stress[:, -1].std() > paths_low_vol[:, -1].std()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

class TestDeterminism:
    def test_same_seed_identical(self) -> None:
        p1 = gbm_paths(S0, MU, SIGMA, T, n=100, seed=99)
        p2 = gbm_paths(S0, MU, SIGMA, T, n=100, seed=99)
        np.testing.assert_array_equal(p1, p2)

    def test_different_seed_different(self) -> None:
        p1 = gbm_paths(S0, MU, SIGMA, T, n=100, seed=1)
        p2 = gbm_paths(S0, MU, SIGMA, T, n=100, seed=2)
        assert not np.array_equal(p1, p2)


# ---------------------------------------------------------------------------
# risk_metrics — core correctness
# ---------------------------------------------------------------------------

class TestVaRCoverage:
    def test_var_breach_rate_near_5pct(self) -> None:
        n_large = 50_000
        paths = gbm_paths(S0, MU, SIGMA, T, n=n_large, seed=123)
        rm = risk_metrics(paths, conf=0.95)
        pnl = (paths[:, -1] - S0) / S0
        breach_rate = float((pnl < -rm["VaR"]).mean())
        assert abs(breach_rate - 0.05) < 0.025


class TestCVaRGeVaR:
    def test_cvar_gte_var(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N, seed=1)
        rm = risk_metrics(paths)
        assert rm["CVaR"] >= rm["VaR"] - 1e-9

    def test_cvar_gte_var_stress(self) -> None:
        paths = regime_paths(S0, np.array([0.0, 0.0, 1.0]), T=T, n=N, seed=2)
        rm = risk_metrics(paths)
        assert rm["CVaR"] >= rm["VaR"] - 1e-9


# ---------------------------------------------------------------------------
# risk_metrics — new diagnostic keys (FIX: transparent VaR)
# ---------------------------------------------------------------------------

class TestRiskMetricsDiagnosticKeys:
    """risk_metrics must always return all_profitable and n_paths."""

    def test_all_keys_present_normal(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N, seed=0)
        rm = risk_metrics(paths)
        for key in ("VaR", "CVaR", "prob_loss", "expected_ret", "p5", "p50", "p95",
                    "all_profitable", "n_paths"):
            assert key in rm, f"Missing key: {key}"

    def test_n_paths_matches_input(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N, seed=0)
        rm = risk_metrics(paths)
        assert rm["n_paths"] == N

    def test_all_profitable_is_bool(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=N, seed=0)
        rm = risk_metrics(paths)
        assert isinstance(rm["all_profitable"], bool)


class TestAllProfitableFlag:
    """Verify all_profitable=True is surfaced correctly instead of zeroing VaR."""

    def test_all_profitable_true_when_every_path_gains(self) -> None:
        # Very high drift, tiny vol, short horizon → all paths finish above S0.
        paths = gbm_paths(100.0, 5.0, 0.001, 3, n=500, seed=1)
        rm = risk_metrics(paths)
        assert rm["all_profitable"] is True
        # VaR must be zero (no loss to report), but prob_loss reveals the truth.
        assert rm["VaR"] == 0.0
        assert rm["CVaR"] == 0.0
        assert rm["prob_loss"] == 0.0

    def test_all_profitable_false_in_normal_conditions(self) -> None:
        # Standard vol, zero drift, long enough horizon → losses exist.
        paths = gbm_paths(S0, 0.0, 0.25, 21, n=N, seed=42)
        rm = risk_metrics(paths)
        assert rm["all_profitable"] is False
        assert rm["VaR"] > 0.0
        assert rm["prob_loss"] > 0.0

    def test_prob_loss_independent_of_all_profitable(self) -> None:
        """prob_loss is computed from raw pnl regardless of the VaR sign."""
        paths = gbm_paths(100.0, 5.0, 0.001, 3, n=500, seed=1)
        rm = risk_metrics(paths)
        # With extreme positive drift, prob_loss should still be ~0 (consistent).
        assert rm["prob_loss"] == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# Low-path warning (FIX: _check_paths guard)
# ---------------------------------------------------------------------------

class TestLowPathWarning:
    def test_warning_fires_below_threshold(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gbm_paths(S0, MU, SIGMA, T, n=100, seed=0)
        assert len(caught) == 1
        assert "recommended minimum" in str(caught[0].message)
        assert caught[0].category is UserWarning

    def test_warning_fires_for_ai_vol(self) -> None:
        sv = np.full(T, SIGMA)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ai_vol_paths(S0, MU, sv, n=100, seed=0)
        assert len(caught) == 1

    def test_warning_fires_for_regime(self) -> None:
        probs = np.array([0.2, 0.6, 0.2])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            regime_paths(S0, probs, T=T, n=100, seed=0)
        assert len(caught) == 1

    def test_no_warning_at_threshold(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gbm_paths(S0, MU, SIGMA, T, n=5_000, seed=0)
        assert len(caught) == 0

    def test_no_warning_above_threshold(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gbm_paths(S0, MU, SIGMA, T, n=10_000, seed=0)
        assert len(caught) == 0


# ---------------------------------------------------------------------------
# forecast_sigma_curve
# ---------------------------------------------------------------------------

class TestForecastSigmaCurve:
    def test_output_shape(self) -> None:
        curve = forecast_sigma_curve(annualised_target=0.20, horizon=21)
        assert curve.shape == (21,)

    def test_output_is_annualised_vol(self) -> None:
        curve = forecast_sigma_curve(annualised_target=0.20, horizon=21)
        assert np.allclose(curve, 0.20, atol=1e-6)

    def test_interpolation_start_end(self) -> None:
        curve = forecast_sigma_curve(
            annualised_target=0.30,
            horizon=21,
            current_annualised=0.10,
        )
        assert abs(curve[0] - 0.10) < 1e-6
        assert abs(curve[-1] - 0.30) < 1e-6

    def test_all_positive(self) -> None:
        curve = forecast_sigma_curve(annualised_target=0.15, horizon=10)
        assert (curve > 0).all()

    def test_monotone_interpolation_upward(self) -> None:
        curve = forecast_sigma_curve(
            annualised_target=0.40, horizon=21, current_annualised=0.10
        )
        assert np.all(np.diff(curve) >= -1e-12)

    def test_monotone_interpolation_downward(self) -> None:
        curve = forecast_sigma_curve(
            annualised_target=0.10, horizon=21, current_annualised=0.40
        )
        assert np.all(np.diff(curve) <= 1e-12)


# ---------------------------------------------------------------------------
# percentile_bands
# ---------------------------------------------------------------------------

class TestPercentileBands:
    def test_bands_shape(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=1000)
        bands = percentile_bands(paths)
        for arr in bands.values():
            assert arr.shape == (T + 1,)

    def test_bands_ordering(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=5000)
        bands = percentile_bands(paths)
        assert (bands[5] <= bands[25]).all()
        assert (bands[25] <= bands[50]).all()
        assert (bands[50] <= bands[75]).all()
        assert (bands[75] <= bands[95]).all()

    def test_all_bands_start_at_S0(self) -> None:
        paths = gbm_paths(S0, MU, SIGMA, T, n=5000)
        bands = percentile_bands(paths)
        for q, arr in bands.items():
            assert abs(arr[0] - S0) < 1e-6, f"Band {q} does not start at S0"
