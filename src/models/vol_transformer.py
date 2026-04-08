from __future__ import annotations

import torch
import torch.nn as nn


class VolWaveTransformer(nn.Module):
    def __init__(
        self,
        n_feat: int = 8,
        d: int = 64,
        heads: int = 4,
        layers: int = 3,
        drop: float = 0.1,
        n_regimes: int = 3,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d))
        self.pos = nn.Embedding(256, d)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=heads,
            dim_feedforward=d * 4,
            dropout=drop,
            activation="gelu",
            batch_first=True,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.vhead = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 32),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(32, 1),
        )
        # Regime head uses stronger regularisation than the vol head.
        # The regime classification task is noisier (labels derived from rolling
        # quantiles carry lag) and showed the sharpest CV -> holdout degradation.
        # Dropout(min(drop*2, 0.4)) doubles the base dropout while capping at 0.4.
        regime_drop = min(drop * 2, 0.4)
        self.rhead = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 32),
            nn.GELU(),
            nn.Dropout(regime_drop),
            nn.Linear(32, n_regimes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, steps, _ = x.shape
        positions = torch.arange(steps, device=x.device).unsqueeze(0)
        hidden = self.enc(self.proj(x) + self.pos(positions))
        context = hidden[:, -1]
        return self.vhead(context).squeeze(-1), self.rhead(context)
