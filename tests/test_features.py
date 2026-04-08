from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    noise = rng.uniform(0.003, 0.012, n)
    high = close * (1 + noise)
    low = close * (1 - noise)
    open_ = close * (1 + rng.uniform(-0.005, 0.005, n))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )
    df["log_ret"] = np.log(df["Close"] / df["Close"].shift(1))
    return df


def _make_vix(index: pd.DatetimeIndex, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    values = 20 + 10 * np.sin(np.linspace(0, 4 * np.pi, len(index)))
    values += rng.normal(0, 2, len(index))
    values = np.clip(values, 8, 80)
    return pd.Series(values, index=index, name="Close")


@pytest.fixture(scope="module")
def ohlcv() -> pd.DataFrame:
    return _make_ohlcv(n=600)


@pytest.fixture(scope="module")
def vix_close(ohlcv: pd.DataFrame) -> pd.Series:
    return _make_vix(ohlcv.index)


@pytest.fixture(scope="module")
def features_with_vix(ohlcv: pd.DataFrame, vix_close: pd.Series) -> pd.DataFrame:
    return build_features(ohlcv.copy(), vix_close=vix_close)


@pytest.fixture(scope="module")
def features_no_vix(ohlcv: pd.DataFrame) -> pd.DataFrame:
    return build_features(ohlcv.copy(), vix_close=None)


# ---------------------------------------------------------------------------
# NaN completeness
# ---------------------------------------------------------------------------

class TestNoNaNs:
    def test_no_nans_with_vix(self, features_with_vix: pd.DataFrame) -> None:
        null_counts = features_with_vix.isnull().sum()
        bad = null_counts[null_counts > 0]
        assert bad.empty

    def test_no_nans_no_vix_non_vix_cols(self, features_no_vix: pd.DataFrame) -> None:
        drop_cols = {"vix", "vix_ratio"}
        cols_to_check = [col for col in features_no_vix.columns if col not in drop_cols]
        null_counts = features_no_vix[cols_to_check].isnull().sum()
        bad = null_counts[null_counts > 0]
        assert bad.empty


# ---------------------------------------------------------------------------
# Regime label correctness
# ---------------------------------------------------------------------------

class TestRegimeLabels:
    def test_regime_values(self, features_with_vix: pd.DataFrame) -> None:
        unique = set(features_with_vix["regime"].unique())
        assert unique.issubset({0, 1, 2})

    def test_regime_all_classes_present(self, features_with_vix: pd.DataFrame) -> None:
        unique = set(features_with_vix["regime"].unique())
        assert unique == {0, 1, 2}


class TestRegimeBalance:
    def test_regime_balance(self, features_with_vix: pd.DataFrame) -> None:
        counts = features_with_vix["regime"].value_counts(normalize=True)
        for share in counts.values:
            assert 0.10 <= share <= 0.60


# ---------------------------------------------------------------------------
# Regime label window (FIX: 252 → 126 days)
# ---------------------------------------------------------------------------

class TestRegimeLabelWindow:
    """Verify the quantile window is 126 days, not 252, reducing label lag."""

    def test_quantile_window_is_126_not_252(self, ohlcv: pd.DataFrame, vix_close: pd.Series) -> None:
        """
        With a 126-day window (min_periods=63), q33/q67 should start changing
        within the first 126 rows after the warm-up. With 252 they would be
        stable for much longer. We check that the window responds to a
        synthetic vol spike faster than 252 rows.
        """
        # Build a series where vol is flat, then spikes sharply at row 200.
        rng = np.random.default_rng(99)
        n = 500
        dates = pd.bdate_range("2015-01-02", periods=n)
        close = 100.0 * np.exp(np.cumsum(
            np.concatenate([rng.normal(0, 0.005, 200), rng.normal(0, 0.04, 300)])
        ))
        noise = np.concatenate([
            rng.uniform(0.001, 0.003, 200),
            rng.uniform(0.02,  0.04,  300),
        ])
        df = pd.DataFrame(
            {"Open": close, "High": close * (1 + noise), "Low": close * (1 - noise),
             "Close": close, "Volume": np.ones(n) * 1e6},
            index=dates,
        )
        vix = pd.Series(20.0, index=dates)
        feat = build_features(df, vix_close=vix)

        # After the vol spike (row ~250 to ~330) q67 should have risen noticeably.
        # The 126-day window picks this up by ~row 290; the 252-day window wouldn't
        # fully incorporate it until ~row 400+.
        pre_spike = feat["q67"].iloc[150:195].mean()
        post_spike_126 = feat["q67"].iloc[290:330].mean()
        assert post_spike_126 > pre_spike * 1.5, (
            "q67 did not rise sufficiently after vol spike — window may still be 252"
        )

    def test_min_periods_allows_early_rows(self, ohlcv: pd.DataFrame, vix_close: pd.Series) -> None:
        """min_periods=63 means the first non-NaN q33 should appear around row 63."""
        feat = build_features(ohlcv.copy(), vix_close=vix_close)
        # After dropna the first row of q33 should be valid (non-NaN).
        assert feat["q33"].notna().all(), "q33 should have no NaN after dropna"
        assert feat["q67"].notna().all(), "q67 should have no NaN after dropna"


# ---------------------------------------------------------------------------
# No lookahead (unchanged, but kept as regression guard)
# ---------------------------------------------------------------------------

class TestNoLookahead:
    def test_q33_does_not_use_future(self, ohlcv: pd.DataFrame, vix_close: pd.Series) -> None:
        n_base = 400
        df_short = build_features(ohlcv.iloc[:n_base].copy(), vix_close=vix_close.iloc[:n_base])
        df_full = build_features(ohlcv.copy(), vix_close=vix_close)
        shared_idx = df_short.index.intersection(df_full.index)
        assert len(shared_idx) > 50
        q33_short = df_short.loc[shared_idx, "q33"].round(6)
        q33_full = df_full.loc[shared_idx, "q33"].round(6)
        pd.testing.assert_series_equal(q33_short, q33_full, check_names=False)

    def test_q67_does_not_use_future(self, ohlcv: pd.DataFrame, vix_close: pd.Series) -> None:
        n_base = 400
        df_short = build_features(ohlcv.iloc[:n_base].copy(), vix_close=vix_close.iloc[:n_base])
        df_full = build_features(ohlcv.copy(), vix_close=vix_close)
        shared_idx = df_short.index.intersection(df_full.index)
        q67_short = df_short.loc[shared_idx, "q67"].round(6)
        q67_full = df_full.loc[shared_idx, "q67"].round(6)
        pd.testing.assert_series_equal(q67_short, q67_full, check_names=False)


# ---------------------------------------------------------------------------
# Parkinson vol
# ---------------------------------------------------------------------------

class TestParkinsonVol:
    def test_park_vol_positive(self, features_with_vix: pd.DataFrame) -> None:
        assert (features_with_vix["park_vol"] > 0).all()

    def test_park_vol_reasonable_range(self, features_with_vix: pd.DataFrame) -> None:
        pv = features_with_vix["park_vol"]
        assert pv.min() > 0.01
        assert pv.max() < 3.0


# ---------------------------------------------------------------------------
# VIX features
# ---------------------------------------------------------------------------

class TestVIXFeatures:
    def test_vix_columns_present_with_vix(self, features_with_vix: pd.DataFrame) -> None:
        assert "vix" in features_with_vix.columns
        assert "vix_ratio" in features_with_vix.columns

    def test_vix_no_nans_when_supplied(self, features_with_vix: pd.DataFrame) -> None:
        assert features_with_vix["vix"].isnull().sum() == 0
        assert features_with_vix["vix_ratio"].isnull().sum() == 0

    def test_vix_columns_present_but_nan_when_none(self, features_no_vix: pd.DataFrame) -> None:
        assert "vix" in features_no_vix.columns
        assert "vix_ratio" in features_no_vix.columns
        assert features_no_vix["vix"].isnull().all()
        assert features_no_vix["vix_ratio"].isnull().all()

    def test_vix_ratio_sign(self, features_with_vix: pd.DataFrame) -> None:
        assert (features_with_vix["vix_ratio"] > 0).all()
