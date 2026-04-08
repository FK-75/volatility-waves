from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from src.benchmarking import ewma_forecast, garch_forecast, kupiec_test


HAS_ARCH = importlib.util.find_spec("arch") is not None


def _returns(n: int, daily_vol: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, daily_vol, n)


class TestKupiecPass:
    def test_pass_on_calibrated_model(self) -> None:
        n = 2000
        sigma = 0.01
        rets = _returns(n, sigma, seed=77)
        var_forecasts = np.full(n, 1.645 * sigma)
        _, pval, _ = kupiec_test(rets, var_forecasts, conf=0.95)
        assert pval is not None
        assert pval > 0.001


class TestKupiecFail:
    def test_fail_on_overcautious_var(self) -> None:
        n = 1000
        sigma = 0.01
        rets = _returns(n, sigma, seed=42)
        var_forecasts = np.full(n, 0.001)
        _, _, result = kupiec_test(rets, var_forecasts, conf=0.95)
        assert result == "FAIL"

    def test_fail_on_very_conservative_var(self) -> None:
        n = 500
        sigma = 0.01
        rets = _returns(n, sigma, seed=10)
        var_forecasts = np.full(n, 100 * sigma)
        _, _, result = kupiec_test(rets, var_forecasts, conf=0.95)
        assert result in {"inconclusive", "FAIL"}


class TestKupiecInconclusive:
    def test_zero_exceedances(self) -> None:
        rets = np.full(100, 0.001)
        var_f = np.full(100, 999.0)
        lr, pval, result = kupiec_test(rets, var_f)
        assert result == "inconclusive"
        assert lr is None
        assert pval is None


class TestKupiecValidation:
    def test_raises_on_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="same shape"):
            kupiec_test(np.zeros(100), np.zeros(99))


class TestEWMAShape:
    def test_shape(self) -> None:
        rets = _returns(500, 0.01)
        curve = ewma_forecast(rets, horizon=21)
        assert curve.shape == (21,)

    def test_all_positive(self) -> None:
        rets = _returns(500, 0.01)
        curve = ewma_forecast(rets, horizon=21)
        assert (curve > 0).all()

    def test_flat_forecast(self) -> None:
        rets = _returns(500, 0.01)
        curve = ewma_forecast(rets, horizon=21)
        assert np.allclose(curve, curve[0])


class TestEWMAMagnitude:
    def test_high_vol_larger_forecast(self) -> None:
        rets_high = _returns(500, 0.03, seed=1)
        rets_low = _returns(500, 0.005, seed=1)
        f_high = ewma_forecast(rets_high, horizon=1)[0]
        f_low = ewma_forecast(rets_low, horizon=1)[0]
        assert f_high > f_low


@pytest.mark.skipif(not HAS_ARCH, reason="arch not installed")
class TestGARCH:
    def test_raises_on_too_few_returns(self) -> None:
        rets = _returns(100, 0.01)
        with pytest.raises(ValueError, match="252"):
            garch_forecast(rets, horizon=21)

    def test_output_shape(self) -> None:
        rets = _returns(500, 0.01, seed=5)
        curve = garch_forecast(rets, horizon=21)
        assert curve.shape == (21,)

    def test_output_positive(self) -> None:
        rets = _returns(500, 0.01, seed=5)
        curve = garch_forecast(rets, horizon=21)
        assert (curve > 0).all()
