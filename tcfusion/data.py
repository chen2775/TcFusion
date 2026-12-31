"""CSV input and reproducible, composition-disjoint data splits."""

import csv
import math
import random
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from pymatgen.core import Structure
from torch import Tensor

from .chemistry import chemistry, fractions, parse_formula
from .graph import Graph, build_graph


@dataclass(frozen=True)
class Sample:
    uid: str
    formula: str
    graph: Graph | None
    chem: Tensor | None
    tc_k: float | None
    group: str
    system: str
    cell_group: str | None = None


def _read_structure(path: Path) -> Structure:
    if not path.is_file():
        raise ValueError(f"Structure file not found: {path}")
    name = path.name.lower()
    text = path.read_text(encoding="utf-8-sig")
    if name.endswith(".cif"):
        from pymatgen.io.cif import CifParser

        parser = CifParser.from_str(text)
        cells = parser.parse_structures(primitive=False, on_error="raise")
        if len(cells) != 1:
            raise ValueError(f"Expected one structure per CIF, found {len(cells)}")
        return cells[0]
    if "poscar" in name or "contcar" in name or name.endswith(".vasp"):
        from pymatgen.io.vasp import Poscar

        poscar = Poscar.from_str(text, read_velocities=False)
        if not poscar.true_names:
            raise ValueError("POSCAR must include element symbols")
        return poscar.structure
    raise ValueError(f"Expected a CIF, POSCAR, CONTCAR or .vasp file: {path}")


def _cell_formula(counts: dict[str, float]) -> str:
    # Preserve noninteger site occupancies and avoid exponential notation.
    return "".join(
        symbol if n == 1 else f"{symbol}{Decimal(f'{n:.12g}'):f}"
        for symbol, n in sorted(counts.items())
    )


def _target(value: str) -> float:
    try:
        t = float(value)
    except ValueError as exc:
        raise ValueError(f"Expected numeric tc_k, got {value!r}") from exc
    if not math.isfinite(t) or t < 0:
        raise ValueError("tc_k must be finite and nonnegative")
    return t


def _key(amounts: dict[str, float]) -> str:
    return "|".join(f"{s}:{amounts[s]:.10f}" for s in sorted(amounts))


def _make_sample(row: dict[str, str], base: Path, mode: str, training: bool) -> Sample:
    tc_k = _target(row["tc_k"]) if training else None
    formula = row.get("formula", "")
    graph = None
    cell_group = None
    if mode == "mlp":
        if not formula:
            raise ValueError("Missing formula for MLP")
        counts = parse_formula(formula)
    else:
        if not row["structure"]:
            raise ValueError("Missing structure path")
        structure = _read_structure(base / row["structure"])
        counts = structure.composition.element_composition.get_el_amt_dict()
        actual = fractions(counts)
        cell_group = _key(actual)
        if formula:
            counts = parse_formula(formula)
            given = fractions(counts)
            if actual.keys() != given.keys() or any(
                abs(actual[k] - given[k]) > 1e-4 for k in given
            ):
                raise ValueError(f"Formula {formula!r} does not match {row['structure']!r}")
        else:
            formula = _cell_formula(counts)
        graph = build_graph(structure)

    amounts = fractions(counts)
    elements = sorted(amounts)
    chem = None if mode == "gnn" else chemistry(counts)
    return Sample(row["id"], formula, graph, chem, tc_k, _key(amounts), "-".join(elements), cell_group)


def load_csv(path: Path, mode: str, *, training: bool) -> list[Sample]:
    """Load a UTF-8 table, resolving relative structure paths beside the CSV.

    Prediction ignores any target column. MLP mode never reads structure files.
    """
    if mode not in {"gnn", "mlp", "fusion", "all"}:
        raise ValueError(f"Unknown model mode: {mode}")
    required = {"id", "formula" if mode == "mlp" else "structure"}
    if training:
        required.add("tc_k")
    samples = []
    seen = set()
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        try:
            headers = [key.strip() for key in reader.fieldnames or []]
            if "" in headers or len(headers) != len(set(headers)):
                raise ValueError(f"{path}: empty or duplicate column names")
            missing = required.difference(headers)
            if missing:
                raise ValueError(f"{path}: missing columns: {', '.join(sorted(missing))}")
            reader.fieldnames = headers
            for row in reader:
                context = f"{path}:{reader.line_num}"
                if None in row or None in row.values():
                    raise ValueError(f"{context}: wrong number of fields")
                row = {key: value.strip() for key, value in row.items()}
                uid = row["id"]
                if not uid or uid in seen:
                    raise ValueError(f"{context}: missing or duplicate id {uid!r}")
                seen.add(uid)
                try:
                    samples.append(_make_sample(row, path.parent, mode, training))
                except Exception as exc:
                    # Structure readers can raise several format-specific errors.
                    raise ValueError(f"{context} (id={uid!r}): {exc}") from exc
        except csv.Error as exc:
            raise ValueError(f"{path}: invalid CSV near line {reader.line_num + 1}: {exc}") from exc
    if not samples:
        raise ValueError(f"{path}: no data rows")
    return samples


def _linked_keys(samples: list[Sample]) -> list[str]:
    """Keep cell and formula ratios together even when a CIF rounds occupancies."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for sample in samples:
        if sample.cell_group is not None:
            a, b = root(sample.group), root(sample.cell_group)
            # Choosing the smaller key keeps the partition independent of row order.
            parent[max(a, b)] = min(a, b)
    return [root(sample.group) for sample in samples]


def split_samples(
    samples: list[Sample], seed: int, by: str = "formula"
) -> dict[str, list[Sample]]:
    """Assign whole groups to train/val/test in approximately 80/10/10 proportions."""
    if by not in {"formula", "system"}:
        raise ValueError("Split by 'formula' or 'system'")
    keys = _linked_keys(samples) if by == "formula" else [s.system for s in samples]
    groups = sorted(set(keys))
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 distinct {by} groups for train/val/test")
    random.Random(seed).shuffle(groups)
    holdout = max(1, round(len(groups) / 10))
    val = set(groups[:holdout])
    test = set(groups[holdout : 2 * holdout])
    splits = {"train": [], "val": [], "test": []}
    for key, sample in zip(keys, samples):
        partition = "val" if key in val else "test" if key in test else "train"
        splits[partition].append(sample)
    return splits
