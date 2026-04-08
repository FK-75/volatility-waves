"""
Rolling VaR backtest over the holdout period.

For each day in the holdout window the script:
  1. Runs the trained model on the preceding `lookback` days to get a vol forecast.
  2. Derives the 1-day VaR directly from the normal quantile: VaR = z * sigma_daily
     (Monte Carlo is the right tool for multi-day paths; for a single step the
      analytical normal quantile is exact and avoids simulation noise.)
  3. Does the same for GARCH(1,1) and EWMA benchmarks using the same formula.
  4. Compares each day's actual log return against the three VaR forecasts.
  5. Runs the Kupiec LR test on each series and prints a results table.

Usage
-----
    python scripts/backtest.py --ticker SPY
    python scripts/backtest.py --ticker AAPL --test-size 504 --conf 0.99 --save
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarking import ewma_forecast, garch_forecast, kupiec_test
from src.models.inference import infer_latest, load_bundle


def normal_var(sigma_daily: float, conf: float) -> float:
    """1-day parametric VaR under normality: z * sigma_daily (positive fraction)."""
    z = float(stats.norm.ppf(conf))
    return z * float(sigma_daily)


def run_backtest(
    ticker: str,
    test_size: int = 252,
    conf: float = 0.95,
) -> dict:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    frame = pd.read_parquet(processed_dir / f"{ticker.upper()}.parquet").sort_index()

    bundle = load_bundle(ticker)
    if bundle is None:
        raise FileNotFoundError(
            f"No checkpoint found for {ticker}. Run: python -m src.train --ticker {ticker}"
        )

    lookback: int = bundle["lookback"]

    context_start = len(frame) - test_size - lookback
    if context_start < 0:
        raise ValueError(
            f"Frame has {len(frame)} rows but needs at least {test_size + lookback} "
            f"for test_size={test_size}, lookback={lookback}."
        )

    holdout_frame = frame.iloc[context_start:].copy()

    # Actual log returns for the test days.
    actual_rets = holdout_frame["log_ret"].iloc[lookback:].to_numpy(dtype=float)
    log_rets_full = holdout_frame["log_ret"].to_numpy(dtype=float)

    ai_vars, garch_vars, ewma_vars = [], [], []

    for i in range(test_size):
        window_end = lookback + i
        window_df = holdout_frame.iloc[:window_end]
        log_ret_window = log_rets_full[:window_end]

        # AI vol: model outputs annualised vol, convert to daily, then parametric VaR.
        vol_pred_ann, _ = infer_latest(bundle, window_df)
        sigma_daily_ai = vol_pred_ann / np.sqrt(252)
        ai_vars.append(normal_var(sigma_daily_ai, conf))

        # GARCH VaR.
        try:
            sigma_daily_garch = garch_forecast(log_ret_window, horizon=1)[0]
        except Exception:
            sigma_daily_garch = ewma_forecast(log_ret_window, horizon=1)[0]
        garch_vars.append(normal_var(sigma_daily_garch, conf))

        # EWMA VaR.
        sigma_daily_ewma = ewma_forecast(log_ret_window, horizon=1)[0]
        ewma_vars.append(normal_var(sigma_daily_ewma, conf))

    ai_vars    = np.array(ai_vars)
    garch_vars = np.array(garch_vars)
    ewma_vars  = np.array(ewma_vars)

    results = {}
    for name, var_series in [("AI vol", ai_vars), ("GARCH", garch_vars), ("EWMA", ewma_vars)]:
        lr, pval, verdict = kupiec_test(actual_rets, var_series, conf=conf)
        breach_rate = float((actual_rets < -var_series).mean())
        results[name] = {
            "breach_rate":          round(breach_rate, 4),
            "expected_breach_rate": round(1 - conf, 4),
            "kupiec_lr":            lr,
            "kupiec_pval":          pval,
            "verdict":              verdict,
            "mean_var":             round(float(var_series.mean()), 4),
        }

    return results


def print_table(results: dict, ticker: str, conf: float) -> None:
    z = stats.norm.ppf(conf)
    print(f"\n{'=' * 68}")
    print(f"  VaR Backtest  {ticker.upper()}   ({conf:.0%} confidence,  z={z:.3f})")
    print(f"{'=' * 68}")
    print(f"{'Model':<14} {'Breach':>8} {'Expected':>9} {'Mean VaR':>9} {'Kupiec LR':>11} {'p-val':>7} {'Result':>8}")
    print("-" * 68)
    for name, r in results.items():
        lr_str = f"{r['kupiec_lr']:.3f}" if r["kupiec_lr"] is not None else "   N/A"
        pv_str = f"{r['kupiec_pval']:.4f}" if r["kupiec_pval"] is not None else "  N/A"
        print(
            f"{name:<14} {r['breach_rate']:>8.2%} {r['expected_breach_rate']:>9.2%}"
            f" {r['mean_var']:>9.2%} {lr_str:>11} {pv_str:>7} {r['verdict']:>8}"
        )
    print("=" * 68)
    print("  PASS = well-calibrated (p > 0.05, cannot reject H0 that breach rate = nominal)")
    print("  FAIL = breach rate is statistically different from nominal")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rolling VaR backtest with Kupiec test.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--test-size", type=int, default=252)
    parser.add_argument("--conf", type=float, default=0.95)
    parser.add_argument("--save", action="store_true", help="Save results JSON to checkpoints/.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = run_backtest(ticker=args.ticker, test_size=args.test_size, conf=args.conf)
    print_table(results, ticker=args.ticker, conf=args.conf)

    if args.save:
        out_path = PROJECT_ROOT / "checkpoints" / f"{args.ticker.upper()}_backtest.json"
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Saved -> {out_path.relative_to(PROJECT_ROOT)}")
