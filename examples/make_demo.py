"""Generate synthetic crystals and invented labels for a TcFusion smoke test.

The cells are illustrative geometries. The labels follow an arbitrary arithmetic
rule with no physical meaning. Queries reuse training-table rows to exercise the
prediction interface, so they must never be used to estimate generalization.
"""

import argparse
import csv
from collections.abc import Iterator
from pathlib import Path

from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter


def crystals() -> Iterator[tuple[str, Structure]]:
    origin = (0, 0, 0)
    center = (0.5, 0.5, 0.5)

    # One-site cells exercise messages from periodic images of the same site.
    for i, symbol in enumerate("Al V Fe Ni Cu Nb Sn W".split()):
        yield symbol, Structure(Lattice.cubic(2.8 + 0.15 * i), [symbol], [origin])

    # Four formulas occur in two geometries to illustrate grouped splitting.
    pairs = [
        ("Li", "F"), ("Na", "Cl"), ("K", "Br"), ("Mg", "O"),
        ("Ca", "O"), ("Cs", "I"), ("Ti", "C"), ("Ti", "N"),
        ("Fe", "Se"), ("Zn", "S"), ("Zr", "C"), ("Ni", "Al"),
    ]
    for i, (a, b) in enumerate(pairs):
        lattice = Lattice.cubic(3.0 + 0.1 * i)
        yield a + b, Structure(lattice, [a, b], [origin, center])
        if i < 4:
            # A two-site primitive rocksalt cell with an FCC lattice.
            lattice = Lattice.rhombohedral(3.5 + 0.2 * i, 60)
            yield a + b, Structure(lattice, [a, b], [origin, center])

    # Two species share a site in each of these cubic perovskite-like cells.
    faces = [(0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    for b in ("Ti", "Zr", "Mn", "Co"):
        for x in (0.25, 0.75):
            formula = f"Ba{1 - x}Sr{x}{b}O3"
            species = [{"Ba": 1 - x, "Sr": x}, b, "O", "O", "O"]
            lattice = Lattice.cubic(4.1 - 0.3 * x)
            yield formula, Structure(lattice, species, [origin, center, *faces])


def toy_target(cell: Structure) -> float:
    counts = cell.composition
    mean_z = sum(el.Z * n for el, n in counts.items()) / counts.num_atoms
    volume_per_atom = cell.volume / counts.num_atoms
    return round(max(0.0, 0.55 * mean_z + 1.8 * (25 - volume_per_atom)), 3)


def make_demo(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"{output} contains files. Choose a new or empty directory.")
    (output / "cifs").mkdir()
    rows = []
    for i, (formula, cell) in enumerate(crystals(), start=1):
        sample_id = f"synthetic_{i:02d}"
        relative = f"cifs/{sample_id}.cif"
        with (output / relative).open("x", encoding="utf-8") as handle:
            handle.write(str(CifWriter(cell)))
        rows.append((sample_id, formula, relative, toy_target(cell)))

    # Include both illustrative LiF structures and a mixed-occupancy example.
    query = [rows[i] for i in (0, 8, 9, 24)]
    fields = ("id", "formula", "structure", "tc_k")
    for name, samples, width in (
        ("train", rows, 4), ("query", query, 3), ("formulas", query, 2)
    ):
        with (output / f"{name}.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(fields[:width])
            writer.writerows(row[:width] for row in samples)
    print(f"Wrote {len(rows)} synthetic examples and {len(query)} queries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or empty directory")
    args = parser.parse_args()
    try:
        make_demo(args.output)
    except FileExistsError as exc:
        parser.error(str(exc))
