"""Scale-invariant formula descriptors for the composition branch."""

import math
import re

import numpy as np
import torch
from pymatgen.core import Element


_ELEMENTS = {e.symbol: e for e in map(Element.from_Z, range(1, 119))}
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_TERM = re.compile(r"([A-Z][a-z]?|\))\s*([0-9]+(?:\.[0-9]+)?|\.[0-9]+)?")
_STAT_SCALES = {
    "element_count": 5,
    "max_fraction": 1,
    "min_fraction": 1,
    "std_fraction": 0.3,
    "mixing_entropy": 1.5,
    "weighted_mean_Z": 60,
    "weighted_std_Z": 30,
    "weighted_mean_group": 15,
    "weighted_mean_period": 6,
    "max_Z": 85,
    "min_Z": 35,
    "range_Z": 80,
}
FEATURE_NAMES = (
    *(f"fraction_{s}" for s in _ELEMENTS),
    *(f"sqrt_fraction_{s}" for s in _ELEMENTS),
    *_STAT_SCALES,
)


def _total(composition: dict[str, float]) -> float:
    for symbol, amount in composition.items():
        if symbol not in _ELEMENTS:
            raise ValueError(f"Unknown element {symbol!r}")
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError(f"Expected a positive finite amount for {symbol}")
    total = float(sum(composition.values()))
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Expected a nonempty composition with a finite total")
    return total


def parse_formula(formula: str) -> dict[str, float]:
    """Parse explicit stoichiometry, e.g. (Ba0.6K0.4)Fe2As2.

    Nested parentheses and digit subscripts are supported. Unresolved
    variables, charges and hydrate separators raise an error.
    """
    text = formula.strip().translate(_SUBSCRIPTS)
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        if text[i] == "(":
            stack.append({})
            i += 1
            continue
        match = _TERM.match(text, i)
        if match is None:
            raise ValueError(f"Invalid formula at position {i + 1}: {formula!r}")
        token, count = match.groups()
        multiplier = float(count or 1)
        if not math.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(f"Expected a positive finite multiplier in {formula!r}")
        if token == ")":
            if len(stack) == 1 or not stack[-1]:
                raise ValueError(f"Unmatched ')' or empty group in {formula!r}")
            terms = stack.pop()
        else:
            terms = {token: 1.0}
        for symbol, amount in terms.items():
            group = stack[-1]
            group[symbol] = group.get(symbol, 0.0) + multiplier * amount
        i = match.end()
    if len(stack) != 1:
        raise ValueError(f"Unclosed parenthesis in {formula!r}")
    _total(stack[0])
    return stack[0]


def fractions(composition: dict[str, float]) -> dict[str, float]:
    """Return the atomic fractions of all elements present."""
    total = _total(composition)
    return {symbol: count / total for symbol, count in composition.items()}


def chemistry(composition: dict[str, float]) -> torch.Tensor:
    """Encode 118 atomic fractions, their square roots and 12 scaled statistics.

    Fraction statistics use only the elements present. The periodic-table
    means and the standard deviation of atomic number use atomic fractions
    as weights. No fitted normalization or cell-size inputs are used.
    """
    ratios = fractions(composition)
    elements = [_ELEMENTS[symbol] for symbol in ratios]
    f = np.array(list(ratios.values()), dtype=float)
    z = np.array([e.Z for e in elements])
    mean_z = f @ z
    stats = np.array(
        [
            len(f), f.max(), f.min(), f.std(),
            -(f * np.log(f + 1e-12)).sum(),
            mean_z, np.sqrt(f @ (z - mean_z) ** 2),
            f @ [e.group for e in elements],
            f @ [e.row for e in elements],
            z.max(), z.min(), np.ptp(z),
        ],
        dtype=np.float32,
    )
    dense = np.zeros(118, dtype=np.float32)
    dense[z - 1] = f
    scaled = stats / np.array(list(_STAT_SCALES.values()))
    features = np.concatenate((4 * dense, 2 * np.sqrt(dense), scaled))
    return torch.from_numpy(features.astype(np.float32))
