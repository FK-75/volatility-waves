"""
Tests that verify training configuration changes are in place.
These tests inspect source-level constants and default arguments —
they don't actually run training, so they complete in milliseconds.
"""
from __future__ import annotations

import inspect

import pytest

from src.train import train_model, evaluate_model
import torch.nn as nn


# ---------------------------------------------------------------------------
# Label smoothing (FIX: regime head overfit)
# ---------------------------------------------------------------------------

class TestLabelSmoothing:
    """
    Both evaluate_model and train_model must use CrossEntropyLoss with
    label_smoothing=0.1. We inspect the source to confirm — this is more
    reliable than mocking, since the smoothing is in a local variable.
    """

    def _ce_smoothing_values(self, fn) -> list[float]:
        src = inspect.getsource(fn)
        import re
        matches = re.findall(r"CrossEntropyLoss\(label_smoothing=([\d.]+)\)", src)
        return [float(m) for m in matches]

    def test_evaluate_model_has_label_smoothing(self) -> None:
        values = self._ce_smoothing_values(evaluate_model)
        assert values, "evaluate_model has no CrossEntropyLoss with label_smoothing"
        assert all(v == pytest.approx(0.1) for v in values), (
            f"Expected label_smoothing=0.1, got {values}"
        )

    def test_train_model_has_label_smoothing(self) -> None:
        values = self._ce_smoothing_values(train_model)
        assert values, "train_model has no CrossEntropyLoss with label_smoothing"
        assert all(v == pytest.approx(0.1) for v in values), (
            f"Expected label_smoothing=0.1, got {values}"
        )


# ---------------------------------------------------------------------------
# Weight decay (FIX: increased regularisation)
# ---------------------------------------------------------------------------

class TestWeightDecay:
    def test_default_weight_decay_is_1e3(self) -> None:
        sig = inspect.signature(train_model)
        wd = sig.parameters["weight_decay"].default
        assert wd == pytest.approx(1e-3), (
            f"Expected weight_decay default=1e-3, got {wd}. "
            "This was increased from 1e-4 to combat regime head overfit."
        )
