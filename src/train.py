from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import TimeSeriesSplit
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from src.models.dataset import VolDataset
from src.models.vol_transformer import VolWaveTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TICKER_DEFAULTS: dict[str, dict[str, float | int]] = {
    "NVDA": {
        "lookback": 42,
        "alpha": 0.4,
    }
}

# All four tickers that participate in the ablation study.
ABLATION_TICKERS = ["SPY", "NVDA", "AAPL", "GLD"]


@dataclass
class FoldMetrics:
    fold: int
    val_loss: float
    val_mae: float
    regime_acc: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(
    dataset: VolDataset,
    indices: Sequence[int],
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:
    subset = Subset(dataset, list(indices))
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle)


def evaluate_model(
    model: VolWaveTransformer,
    loader: DataLoader,
    alpha: float,
    device: torch.device,
) -> dict[str, float]:
    mse = nn.MSELoss()
    # label_smoothing=0.1 reduces overconfidence on the regime head, which showed
    # strong CV-to-holdout accuracy degradation (especially SPY: 71% -> 52%).
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    total_loss = 0.0
    total_mae = 0.0
    total_correct = 0
    total_samples = 0

    model.eval()
    with torch.no_grad():
        for X, y_vol, y_reg in loader:
            X = X.to(device)
            y_vol = y_vol.to(device)
            y_reg = y_reg.to(device)

            vol_pred, reg_logits = model(X)
            loss = (1 - alpha) * mse(vol_pred, y_vol) + alpha * ce(reg_logits, y_reg)

            batch_size = X.size(0)
            total_loss += float(loss.item()) * batch_size
            total_mae += float(torch.abs(vol_pred - y_vol).sum().item())
            total_correct += int((reg_logits.argmax(dim=1) == y_reg).sum().item())
            total_samples += batch_size

    return {
        "loss": total_loss / max(total_samples, 1),
        "mae": total_mae / max(total_samples, 1),
        "regime_acc": total_correct / max(total_samples, 1),
    }


def train_model(
    model: VolWaveTransformer,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    epochs: int,
    alpha: float,
    device: torch.device,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-3,  # increased from 1e-4 to combat regime head overfit
    progress_label: str = "Training",
) -> tuple[VolWaveTransformer, dict[str, float]]:
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] = {"loss": best_loss, "mae": 0.0, "regime_acc": 0.0}

    model.to(device)
    epoch_bar = tqdm(
        range(1, epochs + 1),
        desc=progress_label,
        unit="epoch",
        leave=False,
        dynamic_ncols=True,
    )
    for epoch in epoch_bar:
        model.train()
        for X, y_vol, y_reg in train_loader:
            X = X.to(device)
            y_vol = y_vol.to(device)
            y_reg = y_reg.to(device)

            vol_pred, reg_logits = model(X)
            loss = (1 - alpha) * mse(vol_pred, y_vol) + alpha * ce(reg_logits, y_reg)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()
        metrics = evaluate_model(model, valid_loader, alpha=alpha, device=device)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_metrics = metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        epoch_bar.set_postfix(
            epoch=epoch,
            val_loss=f"{metrics['loss']:.4f}",
            best=f"{best_loss:.4f}",
            reg_acc=f"{metrics['regime_acc']:.2%}",
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint state.")

    model.load_state_dict(best_state)
    model.to(device)
    return model, best_metrics


def time_series_cv(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    lookback: int,
    horizon: int,
    batch_size: int,
    epochs: int,
    alpha: float,
    model_kwargs: dict[str, Any],
    n_splits: int,
    device: torch.device,
) -> list[FoldMetrics]:
    dataset = VolDataset(df, lookback=lookback, horizon=horizon, features=feature_columns)
    sample_index = np.arange(len(dataset))
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
    results: list[FoldMetrics] = []

    fold_bar = tqdm(
        splitter.split(sample_index),
        total=n_splits,
        desc="Walk-forward CV",
        unit="fold",
        dynamic_ncols=True,
    )
    for fold, (train_idx, valid_idx) in enumerate(fold_bar, start=1):
        model = VolWaveTransformer(n_feat=len(feature_columns), **model_kwargs)
        train_loader = make_loader(dataset, train_idx, batch_size=batch_size, shuffle=True)
        valid_loader = make_loader(dataset, valid_idx, batch_size=batch_size, shuffle=False)
        _, metrics = train_model(
            model,
            train_loader=train_loader,
            valid_loader=valid_loader,
            epochs=epochs,
            alpha=alpha,
            device=device,
            progress_label=f"Fold {fold}/{n_splits}",
        )
        fold_metric = FoldMetrics(
            fold=fold,
            val_loss=round(metrics["loss"], 6),
            val_mae=round(metrics["mae"], 6),
            regime_acc=round(metrics["regime_acc"], 6),
        )
        results.append(fold_metric)
        fold_bar.set_postfix(
            fold=fold,
            val_mae=f"{fold_metric.val_mae:.4f}",
            reg_acc=f"{fold_metric.regime_acc:.2%}",
        )
    return results


def make_tail_split(n_samples: int, gap: int, val_fraction: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    val_size = max(gap * 4, int(n_samples * val_fraction))
    if val_size >= n_samples:
        val_size = max(1, n_samples // 3)
    train_end = n_samples - val_size - gap
    if train_end <= 0:
        raise ValueError("Not enough samples to create a chronological validation split.")
    train_idx = np.arange(0, train_end)
    valid_idx = np.arange(n_samples - val_size, n_samples)
    return train_idx, valid_idx


def train_final_model(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    lookback: int,
    horizon: int,
    batch_size: int,
    epochs: int,
    alpha: float,
    model_kwargs: dict[str, Any],
    device: torch.device,
) -> tuple[VolWaveTransformer, dict[str, float]]:
    dataset = VolDataset(df, lookback=lookback, horizon=horizon, features=feature_columns)
    train_idx, valid_idx = make_tail_split(len(dataset), gap=horizon)
    train_loader = make_loader(dataset, train_idx, batch_size=batch_size, shuffle=True)
    valid_loader = make_loader(dataset, valid_idx, batch_size=batch_size, shuffle=False)
    model = VolWaveTransformer(n_feat=len(feature_columns), **model_kwargs)
    return train_model(
        model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        epochs=epochs,
        alpha=alpha,
        device=device,
        progress_label="Final training",
    )


def evaluate_holdout(
    model: VolWaveTransformer,
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    lookback: int,
    horizon: int,
    test_size: int,
    batch_size: int,
    alpha: float,
    device: torch.device,
) -> dict[str, float]:
    if test_size <= lookback + horizon:
        raise ValueError("test_size must be larger than lookback + horizon.")

    context_start = len(df) - test_size - lookback
    if context_start < 0:
        raise ValueError("Not enough rows to build a holdout context window.")

    holdout_df = df.iloc[context_start:].copy()
    holdout_dataset = VolDataset(
        holdout_df,
        lookback=lookback,
        horizon=horizon,
        features=feature_columns,
    )
    indices = np.arange(len(holdout_dataset))
    loader = make_loader(holdout_dataset, indices, batch_size=batch_size, shuffle=False)
    return evaluate_model(model, loader, alpha=alpha, device=device)


def ablation_variants(base_features: Sequence[str], layers: int, alpha: float) -> dict[str, dict[str, Any]]:
    return {
        "full": {
            "feature_columns": list(base_features),
            "layers": layers,
            "alpha": alpha,
        },
        "no_regime_head": {
            "feature_columns": list(base_features),
            "layers": layers,
            "alpha": 0.0,
        },
        "no_vix": {
            "feature_columns": [feat for feat in base_features if feat not in {"vix", "vix_ratio"}],
            "layers": layers,
            "alpha": alpha,
        },
        "one_layer_encoder": {
            "feature_columns": list(base_features),
            "layers": 1,
            "alpha": alpha,
        },
    }


def run_ablation(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    lookback: int,
    horizon: int,
    batch_size: int,
    epochs: int,
    alpha: float,
    base_model_kwargs: dict[str, Any],
    n_splits: int,
    device: torch.device,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    variants = ablation_variants(feature_columns, base_model_kwargs["layers"], alpha)
    variant_bar = tqdm(
        variants.items(),
        total=len(variants),
        desc="Ablation study",
        unit="variant",
        dynamic_ncols=True,
    )
    for name, config in variant_bar:
        model_kwargs = dict(base_model_kwargs)
        model_kwargs["layers"] = config["layers"]
        folds = time_series_cv(
            df=df,
            feature_columns=config["feature_columns"],
            lookback=lookback,
            horizon=horizon,
            batch_size=batch_size,
            epochs=epochs,
            alpha=config["alpha"],
            model_kwargs=model_kwargs,
            n_splits=n_splits,
            device=device,
        )
        maes = [fold.val_mae for fold in folds]
        summary[name] = {
            "mean_mae": round(float(np.mean(maes)), 6),
            "std_mae": round(float(np.std(maes)), 6),
            "folds": [fold.__dict__ for fold in folds],
        }
        variant_bar.set_postfix(
            variant=name,
            mean_mae=f"{summary[name]['mean_mae']:.4f}",
            std=f"{summary[name]['std_mae']:.4f}",
        )
    return summary


def load_processed_frame(ticker: str) -> pd.DataFrame:
    path = PROCESSED_DIR / f"{ticker.upper()}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing processed parquet for {ticker}: {path}")
    return pd.read_parquet(path).sort_index()


def save_training_artifacts(
    ticker: str,
    model: VolWaveTransformer,
    feature_columns: Sequence[str],
    model_kwargs: dict[str, Any],
    lookback: int,
    horizon: int,
    cv_metrics: list[FoldMetrics],
    final_valid: dict[str, float],
    holdout: dict[str, float],
    ablation: dict[str, Any] | None,
) -> Path:
    checkpoint_path = CHECKPOINT_DIR / f"{ticker.upper()}_best.pt"
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "ticker": ticker.upper(),
            "feature_columns": list(feature_columns),
            "lookback": lookback,
            "horizon": horizon,
            "model": model_kwargs,
        },
        "cv": [fold.__dict__ for fold in cv_metrics],
        "final_validation": final_valid,
        "holdout": holdout,
        "ablation": ablation,
    }
    torch.save(payload, checkpoint_path)

    metrics_path = CHECKPOINT_DIR / f"{ticker.upper()}_metrics.json"
    serialisable = {
        "checkpoint": str(checkpoint_path.name),
        "cv": [fold.__dict__ for fold in cv_metrics],
        "final_validation": final_valid,
        "holdout": holdout,
        "ablation": ablation,
    }
    metrics_path.write_text(json.dumps(serialisable, indent=2))
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Volatility Waves Transformer.")
    parser.add_argument("--ticker", default="SPY", help="Processed ticker stem, for example SPY.")
    parser.add_argument("--lookback", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=None, help="Classification-loss weight.")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-size", type=int, default=252)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Optional torch device override.")
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Run the 4-way ablation study and save the summary to checkpoints.",
    )
    return parser.parse_args()


def apply_ticker_defaults(args: argparse.Namespace) -> argparse.Namespace:
    defaults = TICKER_DEFAULTS.get(args.ticker.upper(), {})
    if args.lookback is None:
        args.lookback = int(defaults.get("lookback", 63))
    if args.alpha is None:
        args.alpha = float(defaults.get("alpha", 0.3))
    return args


def main() -> None:
    args = apply_ticker_defaults(parse_args())
    set_seed(args.seed)
    device = get_device(args.device)

    df = load_processed_frame(args.ticker)
    if len(df) <= args.test_size + args.lookback + args.horizon:
        raise ValueError("Processed frame is too short for the requested holdout window.")

    selection_df = df.iloc[: -args.test_size].copy()
    feature_columns = VolDataset.FEATS
    model_kwargs = {
        "d": args.hidden_dim,
        "heads": args.heads,
        "layers": args.layers,
        "drop": args.dropout,
        "n_regimes": 3,
    }

    tqdm.write("Running walk-forward cross-validation...")
    cv_metrics = time_series_cv(
        df=selection_df,
        feature_columns=feature_columns,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        epochs=args.epochs,
        alpha=args.alpha,
        model_kwargs=model_kwargs,
        n_splits=args.n_splits,
        device=device,
    )

    tqdm.write("Training final model on the selected training window...")
    model, final_valid = train_final_model(
        df=selection_df,
        feature_columns=feature_columns,
        lookback=args.lookback,
        horizon=args.horizon,
        batch_size=args.batch_size,
        epochs=args.epochs,
        alpha=args.alpha,
        model_kwargs=model_kwargs,
        device=device,
    )

    tqdm.write("Evaluating holdout window...")
    holdout = evaluate_holdout(
        model=model,
        df=df,
        feature_columns=feature_columns,
        lookback=args.lookback,
        horizon=args.horizon,
        test_size=args.test_size,
        batch_size=args.batch_size,
        alpha=args.alpha,
        device=device,
    )

    ablation = None
    if args.run_ablation:
        tqdm.write("Running ablation study...")
        # Always run ablation across all four canonical tickers so results are
        # comparable regardless of which ticker triggered the training run.
        ablation: dict[str, Any] = {}
        for abl_ticker in ABLATION_TICKERS:
            abl_path = PROCESSED_DIR / f"{abl_ticker.upper()}.parquet"
            if not abl_path.exists():
                tqdm.write(f"  Skipping {abl_ticker} — processed parquet not found.")
                continue
            tqdm.write(f"  Ablation: {abl_ticker}")
            abl_df = pd.read_parquet(abl_path).sort_index()
            # Use the same test_size holdout split as the primary ticker.
            if len(abl_df) <= args.test_size + args.lookback + args.horizon:
                tqdm.write(f"  Skipping {abl_ticker} — frame too short for holdout split.")
                continue
            abl_sel = abl_df.iloc[: -args.test_size].copy()
            ablation[abl_ticker] = run_ablation(
                df=abl_sel,
                feature_columns=feature_columns,
                lookback=args.lookback,
                horizon=args.horizon,
                batch_size=args.batch_size,
                epochs=args.epochs,
                alpha=args.alpha,
                base_model_kwargs=model_kwargs,
                n_splits=args.n_splits,
                device=device,
            )

    checkpoint = save_training_artifacts(
        ticker=args.ticker,
        model=model.cpu(),
        feature_columns=feature_columns,
        model_kwargs=model_kwargs,
        lookback=args.lookback,
        horizon=args.horizon,
        cv_metrics=cv_metrics,
        final_valid={key: round(float(value), 6) for key, value in final_valid.items()},
        holdout={key: round(float(value), 6) for key, value in holdout.items()},
        ablation=ablation,
    )
    tqdm.write(f"Saved checkpoint -> {checkpoint}")


if __name__ == "__main__":
    main()
