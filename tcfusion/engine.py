"""Grouped model comparison, validation selection and batch inference."""

import csv
import json
import platform
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import __version__
from .data import Sample, load_csv, split_samples
from .graph import batch_graphs
from .models import MODES, TARGET_SCALE_K, TcRegressor, to_kelvin


@dataclass(frozen=True)
class Config:
    epochs: int = 60
    batch_size: int = 192
    seed: int = 2023
    split_by: str = "formula"
    device: str = "cpu"

    def __post_init__(self):
        if min(self.epochs, self.batch_size) < 1 or not 0 <= self.seed < 2**32:
            raise ValueError("Use positive epochs and batch size, and a 32-bit unsigned seed")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("Choose cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu")


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Sequence]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, allow_nan=False, indent=2)
        handle.write("\n")


def batches(samples: list[Sample], size: int) -> Iterator[list[Sample]]:
    for start in range(0, len(samples), size):
        yield samples[start : start + size]


def forward(model: TcRegressor, batch: list[Sample], device: str) -> torch.Tensor:
    graph = chem = None
    if model.mode != "mlp":
        graph = batch_graphs([s.graph for s in batch]).to(device)
    if model.mode != "gnn":
        chem = torch.stack([s.chem for s in batch]).to(device)
    return model(graph, chem)


@torch.inference_mode()
def predict(model: TcRegressor, samples: list[Sample], cfg: Config) -> np.ndarray:
    model.eval()
    values = [
        to_kelvin(forward(model, batch, cfg.device)).cpu()
        for batch in batches(samples, cfg.batch_size)
    ]
    result = torch.cat(values).double().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions. Check the training data and weights")
    return result


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    delta = pred - y
    variance = np.sum((y - y.mean()) ** 2)
    return {
        "n": len(y),
        "mae_k": float(np.mean(np.abs(delta))),
        "rmse_k": float(np.sqrt(np.mean(delta**2))),
        "r2": float(1 - np.sum(delta**2) / variance) if variance > 0 else None,
    }


def fit(mode: str, parts: dict[str, list[Sample]], folder: Path, cfg: Config) -> dict:
    """Optimize on train, select an epoch on validation MAE, evaluate test once."""
    folder.mkdir()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = TcRegressor(mode).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=0.00015
    )
    train, val, test = (parts[name] for name in ("train", "val", "test"))
    y_val = np.array([s.tc_k for s in val])
    best_mae = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        shuffled = [train[i] for i in rng.permutation(len(train))]
        for batch in batches(shuffled, cfg.batch_size):
            y = torch.tensor([s.tc_k for s in batch], device=cfg.device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            raw = forward(model, batch, cfg.device)
            loss = F.smooth_l1_loss(raw, torch.asinh(y / TARGET_SCALE_K), beta=0.28)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss. Check tc_k and input features")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        schedule.step()
        val_mae = metrics(y_val, predict(model, val, cfg))["mae_k"]
        history.append((epoch, loss_sum / len(train), val_mae))
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            model.save(folder / "model.npz")

    write_csv(folder / "history.csv", ("epoch", "train_loss", "val_mae_k"), history)
    selected = TcRegressor.load(folder / "model.npz").to(cfg.device)
    estimated = predict(selected, test, cfg)
    y_test = np.array([s.tc_k for s in test])
    write_csv(
        folder / "test.csv",
        ("id", "formula", "tc_k", "pred_tc_k"),
        ((s.uid, s.formula, s.tc_k, value) for s, value in zip(test, estimated)),
    )
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "val_mae_k": best_mae,
        "test": metrics(y_test, estimated),
    }


def train_csv(path: Path, mode: str, output: Path, cfg: Config) -> dict:
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new run directory")
    samples = load_csv(path, mode, training=True)
    parts = split_samples(samples, cfg.seed, cfg.split_by)
    output.mkdir(parents=True)
    write_csv(
        output / "split.csv",
        ("id", "formula", "split"),
        ((s.uid, s.formula, key) for key, rows in parts.items() for s in rows),
    )
    median = float(np.median([s.tc_k for s in parts["train"]]))
    y_test = np.array([s.tc_k for s in parts["test"]])
    summary = {
        "config": asdict(cfg),
        "threads": torch.get_num_threads(),
        "versions": {
            "tcfusion": __version__,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pymatgen": version("pymatgen"),
        },
        "counts": {k: len(v) for k, v in parts.items()},
        "train_median_k": median,
        "median_baseline_test": metrics(y_test, np.full_like(y_test, median)),
        "models": {},
    }
    print("Split sizes", summary["counts"], flush=True)
    for name in MODES if mode == "all" else (mode,):
        result = fit(name, parts, output / name, cfg)
        summary["models"][name] = result
        print(f"{name:>6}  epoch {result['best_epoch']:3d}  test MAE {result['test']['mae_k']:.4f} K", flush=True)
    write_json(output / "metrics.json", summary)
    return summary


def predict_csv(path: Path, weights: list[Path], output: Path, cfg: Config) -> None:
    """Report one column per architecture, averaging same-mode estimates in K."""
    if not weights or len({w.resolve() for w in weights}) != len(weights):
        raise ValueError("Supply one or more distinct checkpoint paths")
    models = [TcRegressor.load(w).to(cfg.device) for w in weights]
    modes = {m.mode for m in models}
    mode = models[0].mode if len(modes) == 1 else "all"
    samples = load_csv(path, mode, training=False)
    estimates = {}
    for name in MODES:
        if name in modes:
            preds = [predict(m, samples, cfg) for m in models if m.mode == name]
            estimates[f"{name}_tc_k"] = np.mean(preds, axis=0)
    write_csv(
        output,
        ("id", "formula", *estimates),
        ((s.uid, s.formula, *values) for s, values in zip(samples, zip(*estimates.values()))),
    )
    print(f"Wrote {len(samples)} predictions to {output}")
