"""Single-branch and jointly trained crystal/composition regressors."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chemistry import FEATURE_NAMES
from .graph import NODE_DIM, Graph

MODES = ("gnn", "mlp", "fusion")
TARGET_SCALE_K = 15.0


def to_kelvin(raw: Tensor) -> Tensor:
    """Invert the training transform and clip negative estimates at zero."""
    return TARGET_SCALE_K * raw.clamp_min(0).sinh()


class PeriodicConv(nn.Module):
    """Aggregate neighbors independently in three distance channels."""

    def __init__(self, width: int):
        super().__init__()
        self.fc = nn.Linear(4 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, h: Tensor, graph: Graph) -> Tensor:
        # Every periodic image contributes, including translated self-images.
        messages = graph.edge.unsqueeze(-1) * h[graph.src].unsqueeze(1)
        pooled = h.new_zeros(len(h), 3, h.shape[1])
        pooled.index_add_(0, graph.dst, messages)
        update = self.fc(torch.cat((h, pooled.flatten(1)), dim=1))
        return h + F.silu(self.norm(update))


def moments(h: Tensor, graph: Graph) -> Tensor:
    """Occupancy-weighted mean and standard deviation within each cell."""
    features = torch.cat((h, h.square()), dim=1)
    pooled = h.new_zeros(graph.n_graphs, features.shape[1])
    pooled.index_add_(0, graph.owner, features * graph.weight[:, None])
    mean, second = pooled.chunk(2, dim=1)
    std = ((second - mean.square()).clamp_min(0) + 1e-5).sqrt()
    return torch.cat((mean, std), dim=1)


class TcRegressor(nn.Module):
    """Select a single encoder or concatenate both 48-dimensional embeddings.

    forward returns asinh(Tc / 15 K). Use to_kelvin on the model outputs.
    The module names also support earlier array-only state dictionaries.
    """

    def __init__(self, mode: str):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown model {mode!r}. Choose from {MODES}")
        self.mode = mode
        if mode in ("gnn", "fusion"):
            self.start = nn.Sequential(nn.Linear(NODE_DIM, 32), nn.SiLU())
            self.convs = nn.ModuleList(PeriodicConv(32) for _ in range(2))
            self.ghead = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Dropout(0.10))
        if mode in ("mlp", "fusion"):
            self.chem = nn.Sequential(
                nn.Linear(len(FEATURE_NAMES), 96),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(96, 48),
                nn.SiLU(),
            )
        self.read = nn.Sequential(
            nn.Linear(96 if mode == "fusion" else 48, 64),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(64, 1),
        )

    def forward(self, graph: Graph | None = None, chem: Tensor | None = None) -> Tensor:
        features = []
        if self.mode != "mlp":
            if graph is None:
                raise ValueError(f"{self.mode} requires a crystal graph")
            h = self.start(graph.x)
            for conv in self.convs:
                h = conv(h, graph)
            features.append(self.ghead(moments(h, graph)))
        if self.mode != "gnn":
            if chem is None or chem.ndim != 2 or chem.shape[1] != len(FEATURE_NAMES):
                raise ValueError(f"{self.mode} requires [batch, 248] chemistry features")
            if self.mode == "fusion" and len(chem) != graph.n_graphs:
                raise ValueError("Graph and chemistry batch sizes differ")
            features.append(self.chem(chem))
        return self.read(torch.cat(features, dim=1)).squeeze(1)

    def save(self, path: Path) -> None:
        """Export numeric arrays, without a serialized Python object."""
        arrays = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items()}
        with path.open("wb") as handle:
            np.savez_compressed(handle, **arrays)

    @classmethod
    def load(cls, path: Path) -> "TcRegressor":
        with np.load(path, allow_pickle=False) as arrays:
            graph = "start.0.weight" in arrays.files
            chem = "chem.0.weight" in arrays.files
            if not (graph or chem):
                raise ValueError(f"Unrecognized checkpoint {path}")
            mode = "fusion" if graph and chem else ("gnn" if graph else "mlp")
            model = cls(mode)
            expected = model.state_dict()
            if set(arrays.files) != set(expected):
                raise ValueError(f"Unexpected parameter names in {path}")
            for key, tensor in expected.items():
                value = arrays[key]
                if value.shape != tensor.shape or value.dtype != np.float32 or not np.isfinite(value).all():
                    raise ValueError(f"Invalid parameter {key} in {path}")
                tensor.copy_(torch.from_numpy(value))
        return model.eval()
