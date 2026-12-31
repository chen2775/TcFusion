import math
import unittest

import torch

from tcfusion.chemistry import FEATURE_NAMES, chemistry, fractions, parse_formula


class ChemistryTests(unittest.TestCase):
    def test_grouped_formulas(self):
        self.assertEqual(
            parse_formula(" (Ba0.6K0.4) Fe₂ As₂ "),
            {"Ba": 0.6, "K": 0.4, "Fe": 2, "As": 2},
        )
        self.assertEqual(
            parse_formula("Ca(Al(OH)2)2O"),
            {"Ca": 1, "Al": 2, "O": 5, "H": 4},
        )

    def test_explicit_amounts_required(self):
        for text in (
            "", " ", "O0", "C0C", "Xx2", "H-2", "Fe2+", "Mg(OH",
            "Mg()2", "Fe)2", "H2(OH)0", "O2.1.3", "2H2O", "CuSO4·5H2O",
            "Ba1-xKxFe2As2", "YBa2Cu3O7−δ",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_formula(text)

    def test_validate_raw_compositions(self):
        for comp in ({}, {"X": 2}, {"B": -1}, {"H": math.inf}, {"C": math.nan}):
            with self.subTest(composition=comp), self.assertRaises(ValueError):
                chemistry(comp)

    def test_invariant_to_scale_and_order(self):
        a, b = parse_formula("MgB2"), parse_formula("B4Mg2")
        self.assertEqual(fractions(a), fractions(b))
        torch.testing.assert_close(chemistry(a), chemistry(b), rtol=0, atol=0)

    def test_feature_order_and_scaling(self):
        self.assertEqual(len(FEATURE_NAMES), 248)
        self.assertEqual(len(set(FEATURE_NAMES)), 248)
        out = chemistry(parse_formula("NaCl"))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.shape, (248,))
        first = torch.zeros(118)
        first[[10, 16]] = 2
        torch.testing.assert_close(out[:118], first)
        torch.testing.assert_close(out[118:236], first.sqrt())
        expected = [
            2 / 5, 0.5, 0.5, 0, math.log(2) / 1.5, 14 / 60,
            3 / 30, 9 / 15, 3 / 6, 17 / 85, 11 / 35, 6 / 80,
        ]
        torch.testing.assert_close(out[236:], torch.tensor(expected))
