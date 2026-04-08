from __future__ import annotations

import warnings

import numpy as np

# Minimum recommended paths for reliable tail-risk estimates.
_MIN_PATHS_WARN = 5_000


def _check_paths(n: int) -> None:
    if n < _MIN_PATHS_WARN:
        warnings.warn(
            f"n={n} paths is below the recommended minimum of {_MIN_PATHS_WARN}. "
            "VaR / CVaR estimates and prob_loss may be unreliable, especially for "
            "short horizons with positive drift where all paths can finish above S0.",
            stacklevel=3,
        )


def regime_parameters(sigma_baseline: float | None = None) -> dict[int, dict[str, float]]:
    if sigma_baseline is not None and sigma_baseline > 0:
        vol_by_regime = {
            0: float(sigma_baseline) * 0.70,
            1: float(sigma_baseline) * 1.00,
            2: float(sigma_baseline) * 1.80,
        }
    else:
        vol_by_regime = {0: 0.10, 1: 0.18, 2: 0.38}

    drift_by_regime = {0: 0.08, 1: 0.07, 2: 0.02}
    return {
        regime: {
            "annualised_vol": vol_by_regime[regime],
            "annualised_drift": drift_by_regime[regime],
        }
        for regime in range(3)
    }


def gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    T: int,
    n: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    _check_paths(n)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n, T))
    increments = (mu - 0.5 * sigma**2) / 252 + sigma * np.sqrt(1 / 252) * shocks
    return np.c_[np.full(n, S0), np.exp(np.log(S0) + np.cumsum(increments, axis=1))]


def ai_vol_paths(
    S0: float,
    mu: float,
    sigma_vec: np.ndarray,
    n: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Time-varying GBM using an annualised volatility curve."""
    _check_paths(n)
    sigma_arr = np.asarray(sigma_vec, dtype=float)
    rng = np.random.default_rng(seed)
    T = len(sigma_arr)
    shocks = rng.standard_normal((n, T))
    sigma = sigma_arr[np.newaxis, :]
    increments = (mu - 0.5 * sigma**2) / 252 + sigma * np.sqrt(1 / 252) * shocks
    return np.c_[np.full(n, S0), np.exp(np.log(S0) + np.cumsum(increments, axis=1))]


def regime_paths(
    S0: float,
    reg_probs: np.ndarray,
    T: int = 21,
    n: int = 10_000,
    seed: int = 42,
    sigma_baseline: float | None = None,
) -> np.ndarray:
    params = regime_parameters(sigma_baseline=sigma_baseline)
    reg_probs = np.asarray(reg_probs, dtype=float)
    reg_probs = reg_probs / reg_probs.sum()  # renormalise to guard against float drift
    rng = np.random.default_rng(seed)
    _check_paths(n)
    paths = np.zeros((n, T + 1), dtype=float)
    paths[:, 0] = S0
    for step in range(T):
        regimes = rng.choice(3, size=n, p=reg_probs)
        sigma = np.array([params[r]["annualised_vol"] / np.sqrt(252) for r in regimes], dtype=float)
        drift = np.array([params[r]["annualised_drift"] / 252 for r in regimes], dtype=float)
        shocks = rng.standard_normal(n)
        paths[:, step + 1] = paths[:, step] * np.exp(drift - 0.5 * sigma**2 + sigma * shocks)
    return paths


def forecast_sigma_curve(
    annualised_target: float,
    horizon: int,
    current_annualised: float | None = None,
) -> np.ndarray:
    """Return an annualised volatility curve for the forecast horizon."""
    target = float(max(annualised_target, 1e-4))
    if current_annualised is None or not np.isfinite(current_annualised):
        annual_curve = np.full(horizon, target, dtype=float)
    else:
        start = float(max(current_annualised, 1e-4))
        annual_curve = np.linspace(start, target, num=horizon, dtype=float)
    return annual_curve


def percentile_bands(
    paths: np.ndarray,
    quantiles: tuple[int, ...] = (5, 25, 50, 75, 95),
) -> dict[int, np.ndarray]:
    return {q: np.percentile(paths, q, axis=0) for q in quantiles}


def risk_metrics(paths: np.ndarray, conf: float = 0.95) -> dict[str, float]:
    S0 = float(paths[0, 0])
    n = paths.shape[0]
    pnl = (paths[:, -1] - S0) / S0

    raw_var = float(-np.percentile(pnl, (1 - conf) * 100))
    # all_profitable: every simulated path ended above S0 at this confidence level.
    # Commonly caused by short horizon + positive drift + too few paths.
    # We surface it transparently so the UI can warn the user.
    all_profitable = raw_var < 0

    if all_profitable:
        var = 0.0
        cvar = 0.0
    else:
        var = raw_var
        tail = pnl[pnl <= -var]
        cvar = float(-tail.mean()) if tail.size else 0.0
        cvar = max(cvar, 0.0)

    return {
        "VaR": round(var, 4),
        "CVaR": round(cvar, 4),
        "prob_loss": round(float((pnl < 0).mean()), 3),
        "expected_ret": round(float(pnl.mean()), 4),
        "p5": round(float(np.percentile(paths[:, -1], 5)), 2),
        "p50": round(float(np.percentile(paths[:, -1], 50)), 2),
        "p95": round(float(np.percentile(paths[:, -1], 95)), 2),
        "all_profitable": all_profitable,
        "n_paths": n,
    }
