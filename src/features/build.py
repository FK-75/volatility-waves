from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def build_features(df: pd.DataFrame, vix_close: pd.Series | None = None) -> pd.DataFrame:
    frame = df.copy().sort_index()
    frame["log_ret"] = np.log(frame["Close"] / frame["Close"].shift(1))
    returns = frame["log_ret"].fillna(0.0)

    for window in [5, 10, 21, 63]:
        frame[f"rvol_{window}"] = returns.rolling(window).std() * np.sqrt(252)

    hl_ratio = (frame["High"] / frame["Low"]).replace(0, np.nan)
    frame["park_vol"] = np.sqrt(
        ((np.log(hl_ratio) ** 2) / (4 * np.log(2))).rolling(21).mean()
    ) * np.sqrt(252)

    frame["vvol"] = frame["rvol_21"].rolling(21).std()

    if vix_close is not None:
        vix = vix_close.reindex(frame.index, method="ffill") / 100.0
        frame["vix"] = vix
        frame["vix_ratio"] = frame["rvol_21"] / vix.clip(lower=0.01)
    else:
        frame["vix"] = np.nan
        frame["vix_ratio"] = np.nan

    # Use a 126-day (half-year) expanding-then-rolling window for regime quantiles.
    # The original 252-day window creates ~6 months of label lag: the regime boundaries
    # shift slowly, so recent vol spikes are mislabelled as "normal" for weeks.
    # 126 days tracks regime transitions ~2x faster while keeping enough history for
    # stable quantile estimates. min_periods=63 avoids NaN at the start of each series.
    frame["q33"] = frame["rvol_21"].rolling(126, min_periods=63).quantile(0.33)
    frame["q67"] = frame["rvol_21"].rolling(126, min_periods=63).quantile(0.67)
    frame["regime"] = np.where(
        frame["rvol_21"] < frame["q33"],
        0,
        np.where(frame["rvol_21"] > frame["q67"], 2, 1),
    )
    required = [
        "log_ret",
        "rvol_5",
        "rvol_10",
        "rvol_21",
        "rvol_63",
        "park_vol",
        "vvol",
        "q33",
        "q67",
        "regime",
    ]
    if vix_close is not None:
        required.extend(["vix", "vix_ratio"])
    return frame.dropna(subset=required).copy()


def load_raw_frame(ticker: str) -> pd.DataFrame:
    path = RAW_DIR / f"{ticker}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing raw parquet for {ticker}: {path}")
    return pd.read_parquet(path).sort_index()


def process_ticker(ticker: str, vix_close: pd.Series | None = None) -> Path:
    raw = load_raw_frame(ticker)
    engineered = build_features(raw, vix_close=vix_close)
    out_path = PROCESSED_DIR / f"{ticker}.parquet"
    engineered.to_parquet(out_path)
    return out_path


def process_all(tickers: Iterable[str] | None = None) -> list[Path]:
    raw_files = sorted(path.stem for path in RAW_DIR.glob("*.parquet"))
    selected = [ticker.upper() for ticker in (tickers or raw_files)]

    if "VIX" not in raw_files:
        raise FileNotFoundError("VIX.parquet is required in data/raw before feature building.")

    vix_close = load_raw_frame("VIX")["Close"]
    outputs: list[Path] = []
    process_list = [ticker for ticker in selected if ticker != "VIX"]
    progress = tqdm(process_list, desc="Building features", unit="ticker", dynamic_ncols=True)
    for ticker in progress:
        progress.set_postfix(ticker=ticker)
        out_path = process_ticker(ticker, vix_close=vix_close)
        frame = pd.read_parquet(out_path)
        tqdm.write(f"{ticker}: {len(frame)} rows -> {out_path.relative_to(PROJECT_ROOT)}")
        outputs.append(out_path)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leakage-safe volatility features.")
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Optional subset of raw parquet stems to process.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_all(tickers=args.tickers)
