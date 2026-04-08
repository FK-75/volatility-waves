from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.dataset import VolDataset


def _make_feature_df(n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n)
    data = {col: rng.uniform(0.01, 0.5, n) for col in VolDataset.FEATS}
    data["rvol_21"] = rng.uniform(0.05, 0.50, n)
    data["regime"] = rng.integers(0, 3, n)
    return pd.DataFrame(data, index=idx)


class TestTooShort:
    def test_raises_value_error_when_too_short(self) -> None:
        lookback, horizon = 63, 21
        df_short = _make_feature_df(n=lookback + horizon)
        with pytest.raises(ValueError, match="too short"):
            VolDataset(df_short, lookback=lookback, horizon=horizon)

    def test_does_not_raise_when_just_enough(self) -> None:
        lookback, horizon = 63, 21
        df = _make_feature_df(n=lookback + horizon + 2)
        ds = VolDataset(df, lookback=lookback, horizon=horizon)
        assert len(ds) >= 1


class TestMissingColumns:
    def test_raises_key_error_missing_feature(self) -> None:
        df = _make_feature_df(n=300).drop(columns=["park_vol"])
        with pytest.raises(KeyError, match="park_vol"):
            VolDataset(df)

    def test_raises_key_error_missing_regime(self) -> None:
        df = _make_feature_df(n=300).drop(columns=["regime"])
        with pytest.raises(KeyError, match="regime"):
            VolDataset(df)


class TestLen:
    @pytest.mark.parametrize(
        "n,lookback,horizon",
        [
            (300, 63, 21),
            (200, 30, 10),
            (500, 63, 21),
        ],
    )
    def test_len_formula(self, n: int, lookback: int, horizon: int) -> None:
        df = _make_feature_df(n=n)
        ds = VolDataset(df, lookback=lookback, horizon=horizon)
        expected = n - lookback - horizon
        assert len(ds) == expected


class TestGetItem:
    @pytest.fixture(scope="class")
    def dataset(self) -> VolDataset:
        return VolDataset(_make_feature_df(n=300), lookback=63, horizon=21)

    def test_x_shape(self, dataset: VolDataset) -> None:
        X, _, _ = dataset[0]
        assert X.shape == (63, len(VolDataset.FEATS))

    def test_x_dtype(self, dataset: VolDataset) -> None:
        X, _, _ = dataset[0]
        assert X.dtype == torch.float32

    def test_y_vol_scalar(self, dataset: VolDataset) -> None:
        _, y_vol, _ = dataset[0]
        assert y_vol.ndim == 0
        assert y_vol.dtype == torch.float32

    def test_y_reg_scalar(self, dataset: VolDataset) -> None:
        _, _, y_reg = dataset[0]
        assert y_reg.ndim == 0
        assert y_reg.dtype == torch.long

    def test_last_item_accessible(self, dataset: VolDataset) -> None:
        _ = dataset[len(dataset) - 1]


class TestYVolTarget:
    def test_y_vol_is_mean_of_horizon(self) -> None:
        df = _make_feature_df(n=300)
        ds = VolDataset(df, lookback=63, horizon=21)
        rvol = df["rvol_21"].to_numpy(dtype=np.float32)

        for sample_idx in range(min(10, len(ds))):
            _, y_vol, _ = ds[sample_idx]
            row_i = 63 + sample_idx
            expected = float(rvol[row_i : row_i + 21].mean())
            assert abs(float(y_vol.item()) - expected) < 1e-5


class TestYRegValues:
    def test_y_reg_in_valid_range(self) -> None:
        df = _make_feature_df(n=300)
        ds = VolDataset(df, lookback=63, horizon=21)
        for idx in range(len(ds)):
            _, _, y_reg = ds[idx]
            assert int(y_reg.item()) in {0, 1, 2}


class TestSampleIndices:
    def test_subset_len(self) -> None:
        df = _make_feature_df(n=300)
        subset_idx = [0, 5, 10, 20]
        ds = VolDataset(df, lookback=63, horizon=21, sample_indices=subset_idx)
        assert len(ds) == len(subset_idx)

    def test_subset_values_match_full(self) -> None:
        df = _make_feature_df(n=300)
        ds_full = VolDataset(df, lookback=63, horizon=21)
        subset_idx = [0, 3, 7]
        ds_subset = VolDataset(df, lookback=63, horizon=21, sample_indices=subset_idx)

        for pos, orig_idx in enumerate(subset_idx):
            X_full, yv_full, yr_full = ds_full[orig_idx]
            X_sub, yv_sub, yr_sub = ds_subset[pos]
            torch.testing.assert_close(X_full, X_sub)
            torch.testing.assert_close(yv_full, yv_sub)
            assert int(yr_full) == int(yr_sub)


class TestSampleDates:
    def test_dates_length(self) -> None:
        df = _make_feature_df(n=300)
        ds = VolDataset(df, lookback=63, horizon=21)
        assert len(ds.sample_dates) == len(ds)

    def test_first_date_is_row_lookback(self) -> None:
        df = _make_feature_df(n=300)
        ds = VolDataset(df, lookback=63, horizon=21)
        expected_date = df.index[63]
        assert ds.sample_dates[0] == expected_date
