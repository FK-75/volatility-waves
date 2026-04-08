from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from src.models.dataset import VolDataset
from src.models.vol_transformer import VolWaveTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "d": 64,
    "heads": 4,
    "layers": 3,
    "drop": 0.1,
    "n_regimes": 3,
}


def load_bundle(ticker: str, checkpoint_dir: Path | None = None) -> dict[str, Any] | None:
    ckpt_dir = checkpoint_dir or CHECKPOINT_DIR
    candidates = [
        ckpt_dir / f"{ticker.upper()}_best.pt",
        ckpt_dir / "best.pt",
    ]
    checkpoint_path = next((path for path in candidates if path.exists()), None)
    if checkpoint_path is None:
        return None

    payload = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(payload, dict) and "state_dict" in payload:
        config = payload.get("config", {})
        feature_columns = config.get("feature_columns", VolDataset.FEATS)
        model_config = {**DEFAULT_MODEL_CONFIG, **config.get("model", {})}
        lookback = int(config.get("lookback", 63))
        horizon = int(config.get("horizon", 21))

        model = VolWaveTransformer(n_feat=len(feature_columns), **model_config)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return {
            "model": model,
            "feature_columns": feature_columns,
            "lookback": lookback,
            "horizon": horizon,
            "metrics": payload.get("holdout", {}),
            "path": checkpoint_path.name,
        }

    model = VolWaveTransformer()
    model.load_state_dict(payload)
    model.eval()
    return {
        "model": model,
        "feature_columns": VolDataset.FEATS,
        "lookback": 63,
        "horizon": 21,
        "metrics": {},
        "path": checkpoint_path.name,
    }


def infer_latest(bundle: dict[str, Any], frame: "pd.DataFrame") -> tuple[float, np.ndarray]:
    model: VolWaveTransformer = bundle["model"]
    feature_columns: list[str] = bundle["feature_columns"]
    lookback: int = bundle["lookback"]

    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Frame is missing required columns: {missing}")
    if len(frame) < lookback:
        raise ValueError(
            f"Frame has {len(frame)} rows but lookback={lookback}. Need at least `lookback` rows."
        )

    window = frame[feature_columns].tail(lookback).to_numpy(dtype=np.float32)
    X = torch.from_numpy(window).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        vol_tensor, reg_logits = model(X)
        reg_probs = torch.softmax(reg_logits, dim=-1).squeeze(0).cpu().numpy()
    return float(vol_tensor.item()), reg_probs


def infer_rolling(
    bundle: dict[str, Any],
    frame: "pd.DataFrame",
    show_progress: bool = True,
) -> "pd.DataFrame":
    import pandas as pd

    model: VolWaveTransformer = bundle["model"]
    feature_columns: list[str] = bundle["feature_columns"]
    lookback: int = bundle["lookback"]

    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Frame is missing required columns: {missing}")
    if len(frame) < lookback + 1:
        raise ValueError("Frame is too short for rolling inference.")

    values = frame[feature_columns].to_numpy(dtype=np.float32)
    records: list[dict[str, float | int | Any]] = []

    model.eval()
    with torch.no_grad():
        iterator = range(lookback, len(frame))
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(frame) - lookback,
                desc="Rolling inference",
                unit="window",
                dynamic_ncols=True,
            )
        for idx in iterator:
            window = values[idx - lookback : idx]
            X = torch.from_numpy(window).unsqueeze(0)
            vol_pred, reg_logits = model(X)
            probs = torch.softmax(reg_logits, dim=-1).squeeze(0).cpu().numpy()
            records.append(
                {
                    "date": frame.index[idx],
                    "vol_pred": float(vol_pred.item()),
                    "regime_pred": int(probs.argmax()),
                    "prob_low": float(probs[0]),
                    "prob_normal": float(probs[1]),
                    "prob_stress": float(probs[2]),
                }
            )

    return pd.DataFrame(records).set_index("date")
