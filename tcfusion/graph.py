"""Occupancy-aware crystal graphs with one edge per periodic neighbor image."""

from dataclasses import dataclass

import numpy as np
import torch
from pymatgen.core import Element, Structure
from torch import Tensor

CUTOFF = 5.0  # angstroms
NODE_DIM = 143
_RADIAL_CENTERS = np.linspace(1.0, 4.8, 20)
_RELATION_CENTERS = np.array([2.0, 3.15, 4.45])


@dataclass(frozen=True)
class Graph:
    """A crystal or a disjoint batch of crystals.

    Each row of edge holds three distance-channel coefficients for src -> dst.
    Site weights sum to one within each crystal, indexed by owner.
    """

    x: Tensor  # [N, 143]
    src: Tensor  # [E]
    dst: Tensor  # [E]
    edge: Tensor  # [E, 3]
    weight: Tensor  # [N]
    owner: Tensor  # [N]
    n_graphs: int

    def to(self, device: torch.device | str) -> "Graph":
        return Graph(
            self.x.to(device),
            self.src.to(device),
            self.dst.to(device),
            self.edge.to(device),
            self.weight.to(device),
            self.owner.to(device),
            self.n_graphs,
        )


def _site_fractions(structure: Structure) -> np.ndarray:
    fractions = np.zeros((len(structure), 118))
    for i, site in enumerate(structure):
        for element, amount in site.species.element_composition.items():
            if not isinstance(element, Element):
                raise ValueError(f"Unknown element at site {i}: {element}")
            if not np.isfinite(amount) or amount < 0:
                raise ValueError(f"Invalid occupancy at site {i}")
            fractions[i, element.Z - 1] += amount
        if not 0 < fractions[i].sum() <= 1.001:
            raise ValueError(f"Invalid total occupancy at site {i}")
    return fractions


def build_graph(structure: Structure) -> Graph:
    """Encode all sites in a 3D periodic cell, including disordered sites."""
    n = len(structure)
    if not n or not all(structure.pbc):
        raise ValueError("Expected a nonempty 3D periodic structure")
    if not np.isfinite(structure.frac_coords).all() or not np.isfinite(structure.volume):
        raise ValueError("Nonfinite coordinates or cell volume")
    if structure.volume <= 0 or min(structure.lattice.abc) < 0.65:
        raise ValueError("Degenerate cell or periodic sites closer than 0.65 Å")

    fractions = _site_fractions(structure)
    occupancy = fractions.sum(axis=1)
    # Exclude only the zero-distance self pair. Different images of a single
    # site are separate neighbors even when src and dst indices coincide.
    dst, src, _, distance = structure.get_neighbor_list(CUTOFF, exclude_self=True)
    if not np.isfinite(distance).all() or np.any(distance < 0.65):
        raise ValueError("Invalid neighbor distance or sites closer than 0.65 Å")
    distance = np.rint(distance * 10_000) / 10_000
    nearest = np.full(n, np.inf)
    np.minimum.at(nearest, dst, distance)
    if not np.isfinite(nearest).all():
        raise ValueError(f"At least one site has no neighbors within {CUTOFF} Å")

    def incoming(values: np.ndarray) -> np.ndarray:
        total = np.zeros((n, *values.shape[1:]))
        np.add.at(total, dst, values)
        return total

    w = occupancy[src]
    radial = np.exp(-0.5 * ((distance[:, None] - _RADIAL_CENTERS) / 0.19) ** 2)
    coordination = incoming(w * (distance <= 1.25 * nearest[dst]))
    mean_distance = incoming(w * distance) / incoming(w)
    spacing = np.cbrt(structure.volume / occupancy.sum())
    x = np.column_stack(
        (
            3 * fractions,
            0.5 * np.log1p(incoming(w[:, None] * radial)),
            occupancy,
            nearest / 3,
            coordination / 10,
            mean_distance / 4,
            np.full(n, spacing / 3),
        )
    )

    # The 0.5 offset suppresses channels with little support in a site's shell.
    kernels = np.exp(-0.5 * ((distance[:, None] - _RELATION_CENTERS) / 0.48) ** 2)
    raw = w[:, None] * kernels
    edge = raw / (incoming(raw)[dst] + 0.5)
    return Graph(
        x=torch.as_tensor(x, dtype=torch.float32),
        src=torch.as_tensor(src, dtype=torch.long),
        dst=torch.as_tensor(dst, dtype=torch.long),
        edge=torch.as_tensor(edge, dtype=torch.float32),
        weight=torch.as_tensor(occupancy / occupancy.sum(), dtype=torch.float32),
        owner=torch.zeros(n, dtype=torch.long),
        n_graphs=1,
    )


def batch_graphs(graphs: list[Graph]) -> Graph:
    """Concatenate graphs without creating edges between distinct crystals."""
    if not graphs:
        raise ValueError("Cannot batch an empty graph list")
    src, dst, owner = [], [], []
    offset = count = 0
    for graph in graphs:
        src.append(graph.src + offset)
        dst.append(graph.dst + offset)
        owner.append(graph.owner + count)
        offset += len(graph.x)
        count += graph.n_graphs
    return Graph(
        x=torch.cat([g.x for g in graphs]),
        src=torch.cat(src),
        dst=torch.cat(dst),
        edge=torch.cat([g.edge for g in graphs]),
        weight=torch.cat([g.weight for g in graphs]),
        owner=torch.cat(owner),
        n_graphs=count,
    )
