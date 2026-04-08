"""
Tests for VolWaveTransformer architecture changes.

These tests inspect the model structure directly (dropout values, head
separation) without needing a GPU or full training run — so they run
quickly in CI even without CUDA.

Note: torch is required. If it is not installed these tests are skipped
via the importorskip mechanism.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn


from src.models.vol_transformer import VolWaveTransformer  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dropout_values(module: nn.Module) -> list[float]:
    return [m.p for m in module.modules() if isinstance(m, nn.Dropout)]


# ---------------------------------------------------------------------------
# Regime head dropout (FIX: doubled vs vol head, capped at 0.4)
# ---------------------------------------------------------------------------

class TestRegimeHeadDropout:
    @pytest.mark.parametrize("drop", [0.1, 0.2])
    def test_rhead_dropout_is_double_vhead(self, drop: float) -> None:
        model = VolWaveTransformer(n_feat=9, drop=drop)
        vhead_drops = _dropout_values(model.vhead)
        rhead_drops = _dropout_values(model.rhead)
        assert vhead_drops == [drop], f"vhead dropout should be {drop}, got {vhead_drops}"
        assert rhead_drops == [drop * 2], f"rhead dropout should be {drop*2}, got {rhead_drops}"

    @pytest.mark.parametrize("drop,expected_rhead", [
        (0.3, 0.4),   # 0.3 * 2 = 0.6 → capped at 0.4
        (0.25, 0.4),  # 0.25 * 2 = 0.5 → capped at 0.4
        (0.2, 0.4),   # 0.2 * 2 = 0.4 → exactly at cap
    ])
    def test_rhead_dropout_capped_at_0_4(self, drop: float, expected_rhead: float) -> None:
        model = VolWaveTransformer(n_feat=9, drop=drop)
        rhead_drops = _dropout_values(model.rhead)
        assert rhead_drops == [expected_rhead], (
            f"rhead dropout for drop={drop} should be capped at {expected_rhead}, got {rhead_drops}"
        )

    def test_vhead_dropout_unchanged_at_cap(self) -> None:
        """vol head must NOT be affected by the regime cap logic."""
        model = VolWaveTransformer(n_feat=9, drop=0.3)
        vhead_drops = _dropout_values(model.vhead)
        assert vhead_drops == [0.3]


# ---------------------------------------------------------------------------
# Forward pass shapes
# ---------------------------------------------------------------------------

class TestForwardShape:
    def test_vol_head_output_scalar_per_sample(self) -> None:
        model = VolWaveTransformer(n_feat=9, d=32, heads=4, layers=2, drop=0.1)
        model.eval()
        x = torch.randn(4, 63, 9)
        with torch.no_grad():
            vol, reg = model(x)
        assert vol.shape == (4,), f"Expected (batch,), got {vol.shape}"
        assert reg.shape == (4, 3), f"Expected (batch, 3), got {reg.shape}"

    def test_regime_logits_not_probabilities(self) -> None:
        """rhead outputs raw logits — softmax is applied in inference, not here."""
        model = VolWaveTransformer(n_feat=9, d=32, heads=4, layers=2, drop=0.1)
        model.eval()
        x = torch.randn(2, 63, 9)
        with torch.no_grad():
            _, reg = model(x)
        # Raw logits don't sum to 1; softmax(logits) do.
        row_sums = reg.sum(dim=-1)
        assert not torch.allclose(row_sums, torch.ones(2), atol=0.01), (
            "rhead appears to be outputting probabilities (sum≈1) — should be raw logits"
        )

    @pytest.mark.parametrize("batch", [1, 8, 32])
    def test_batch_size_independence(self, batch: int) -> None:
        model = VolWaveTransformer(n_feat=9, d=32, heads=4, layers=2, drop=0.0)
        model.eval()
        x = torch.randn(batch, 63, 9)
        with torch.no_grad():
            vol, reg = model(x)
        assert vol.shape[0] == batch
        assert reg.shape[0] == batch

    def test_single_sample_no_error(self) -> None:
        model = VolWaveTransformer(n_feat=9)
        model.eval()
        x = torch.randn(1, 63, 9)
        with torch.no_grad():
            vol, reg = model(x)
        assert vol.shape == (1,)

    def test_custom_n_regimes(self) -> None:
        model = VolWaveTransformer(n_feat=9, n_regimes=5)
        model.eval()
        x = torch.randn(2, 63, 9)
        with torch.no_grad():
            _, reg = model(x)
        assert reg.shape == (2, 5)


# ---------------------------------------------------------------------------
# Parameter count sanity
# ---------------------------------------------------------------------------

class TestParameterCount:
    def test_model_has_parameters(self) -> None:
        model = VolWaveTransformer(n_feat=9)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params > 10_000, "Model seems unexpectedly small"

    def test_vol_head_fewer_params_than_encoder(self) -> None:
        model = VolWaveTransformer(n_feat=9, d=64, layers=3)
        enc_params = sum(p.numel() for p in model.enc.parameters())
        vhead_params = sum(p.numel() for p in model.vhead.parameters())
        assert enc_params > vhead_params
