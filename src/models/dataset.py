from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class VolDataset(Dataset):
    FEATS = [
        "log_ret",
        "rvol_5",
        "rvol_10",
        "rvol_21",
        "rvol_63",
        "park_vol",
        "vvol",
        "vix",
        "vix_ratio",
    ]

    def __init__(
        self,
        df: pd.DataFrame,
        lookback: int = 63,
        horizon: int = 21,
        features: Sequence[str] | None = None,
        sample_indices: Sequence[int] | None = None,
    ) -> None:
        self.lookback = lookback
        self.horizon = horizon
        self.features = list(features or self.FEATS)

        missing = [feature for feature in self.features if feature not in df.columns]
        missing += [label for label in ["rvol_21", "regime"] if label not in df.columns]
        if missing:
            raise KeyError(f"Missing required columns: {sorted(set(missing))}")
        if len(df) <= lookback + horizon:
            raise ValueError("DataFrame is too short for the requested lookback and horizon.")

        values = df[self.features].to_numpy(dtype=np.float32)
        rvol = df["rvol_21"].to_numpy(dtype=np.float32)
        regime = df["regime"].to_numpy(dtype=np.int64)

        X, y_vol, y_reg, dates = [], [], [], []
        for idx in range(lookback, len(df) - horizon):
            X.append(values[idx - lookback : idx])
            y_vol.append(rvol[idx : idx + horizon].mean())
            y_reg.append(int(regime[idx]))
            dates.append(df.index[idx])

        self.X = np.asarray(X, dtype=np.float32)
        self.y_vol = np.asarray(y_vol, dtype=np.float32)
        self.y_reg = np.asarray(y_reg, dtype=np.int64)
        self.sample_dates = np.asarray(dates)

        if sample_indices is not None:
            selection = np.asarray(sample_indices, dtype=np.int64)
            self.X = self.X[selection]
            self.y_vol = self.y_vol[selection]
            self.y_reg = self.y_reg[selection]
            self.sample_dates = self.sample_dates[selection]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.X[index]),
            torch.tensor(self.y_vol[index], dtype=torch.float32),
            torch.tensor(self.y_reg[index], dtype=torch.long),
        )
