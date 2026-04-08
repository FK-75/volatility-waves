from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TICKERS = ["SPY", "AAPL", "NVDA", "GLD", "^VIX"]


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df


def fetch_ticker(
    ticker: str,
    start: str = "2010-01-01",
    end: str = "2024-12-31",
) -> Path:
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    df = _flatten_columns(df).sort_index()
    if df.empty:
        raise ValueError(f"No data returned for {ticker}.")

    df["log_ret"] = np.log(df["Close"] / df["Close"].shift(1))
    out_path = RAW_DIR / f"{ticker.replace('^', '')}.parquet"
    df.to_parquet(out_path)
    return out_path


def fetch_all(
    tickers: list[str] | None = None,
    start: str = "2010-01-01",
    end: str = "2024-12-31",
) -> list[Path]:
    paths: list[Path] = []
    ticker_list = tickers or TICKERS
    progress = tqdm(ticker_list, desc="Downloading tickers", unit="ticker", dynamic_ncols=True)
    for ticker in progress:
        progress.set_postfix(ticker=ticker)
        out_path = fetch_ticker(ticker=ticker, start=start, end=end)
        frame = pd.read_parquet(out_path)
        tqdm.write(f"{ticker}: {len(frame)} rows -> {out_path.relative_to(PROJECT_ROOT)}")
        paths.append(out_path)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download raw OHLCV data from Yahoo Finance.")
    parser.add_argument("--start", default="2010-01-01", help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end", default="2024-12-31", help="End date in YYYY-MM-DD format.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=TICKERS,
        help="Tickers to download. Use VIX instead of ^VIX when passing through the shell.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cli_tickers = ["^VIX" if ticker.upper() == "VIX" else ticker.upper() for ticker in args.tickers]
    fetch_all(tickers=cli_tickers, start=args.start, end=args.end)
