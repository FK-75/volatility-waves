from __future__ import annotations

import numpy as np
from scipy import stats


def ewma_forecast(
    log_rets: np.ndarray,
    horizon: int = 21,
    lam: float = 0.94,
    warmup: int = 252,
) -> np.ndarray:
    series = np.asarray(log_rets, dtype=float)
    series = series[np.isfinite(series)]
    if series.size == 0:
        raise ValueError("log_rets must contain at least one finite return.")

    tail = series[-warmup:] if len(series) > warmup else series
    variance = float(np.var(tail, ddof=1)) if len(tail) > 1 else float(tail[0] ** 2)
    for ret in tail:
        variance = lam * variance + (1.0 - lam) * float(ret) ** 2

    daily_vol = float(np.sqrt(max(variance, 1e-12)))
    return np.full(horizon, daily_vol, dtype=float)


def garch_forecast(log_rets: np.ndarray, horizon: int = 21) -> np.ndarray:
    try:
        from arch import arch_model
    except ImportError as exc:
        raise ImportError("Install `arch` to run the GARCH benchmark.") from exc

    series = np.asarray(log_rets, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < 252:
        raise ValueError("GARCH(1,1) needs at least 252 returns for a stable fit.")

    model = arch_model(series * 100, vol="Garch", p=1, q=1)
    result = model.fit(disp="off", show_warning=False)
    forecast = result.forecast(horizon=horizon, reindex=False)
    return np.sqrt(forecast.variance.iloc[-1].values / 10_000.0)


def kupiec_test(
    actual_rets: np.ndarray,
    var_forecasts: np.ndarray,
    conf: float = 0.95,
) -> tuple[float | None, float | None, str]:
    realised = np.asarray(actual_rets, dtype=float)
    forecasts = np.asarray(var_forecasts, dtype=float)
    if realised.shape != forecasts.shape:
        raise ValueError("actual_rets and var_forecasts must have the same shape.")

    T = len(realised)
    p = 1 - conf
    exceedances = int((realised < -forecasts).sum())
    if exceedances == 0 or exceedances == T:
        return None, None, "inconclusive"

    phat = exceedances / T
    lr = -2 * (
        exceedances * np.log(p / phat)
        + (T - exceedances) * np.log((1 - p) / (1 - phat))
    )
    pvalue = 1 - stats.chi2.cdf(lr, df=1)
    return round(float(lr), 3), round(float(pvalue), 4), "PASS" if pvalue > 0.05 else "FAIL"
