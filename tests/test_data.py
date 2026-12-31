import tempfile
import unittest
from pathlib import Path

import torch
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

from tcfusion.chemistry import chemistry, parse_formula
from tcfusion.data import load_csv, split_samples


class TestData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "samples.csv"

    def load(self, text, mode="mlp", training=True):
        self.csv.write_text(text, encoding="utf-8-sig")
        return load_csv(self.csv, mode, training=training)

    def test_mlp_and_prediction_ignore_unused_columns(self):
        data = "id,formula,structure,tc_k\n001,(FeSe)2,missing.cif,0\n"
        sample, = self.load(data)
        self.assertEqual((sample.uid, sample.formula), ("001", "(FeSe)2"))
        self.assertEqual(sample.tc_k, 0)
        self.assertIsNone(sample.graph)
        self.assertEqual(sample.chem.shape, (248,))
        query, = self.load(data, training=False)
        self.assertIsNone(query.tc_k)

    def test_cif_occupancies_and_consistency(self):
        cell = Structure(Lattice.cubic(4), [{"Na": 0.25, "K": 0.75}], [[0, 0, 0]])
        (self.root / "cells").mkdir()
        (self.root / "cells" / "mixed.cif").write_text(str(CifWriter(cell)), encoding="utf-8")
        row = "id,structure\nmix,cells/mixed.cif\n"
        sample, = self.load(row, "fusion", False)
        self.assertEqual(sample.graph.x.shape, (1, 143))
        self.assertEqual(parse_formula(sample.formula), {"K": 0.75, "Na": 0.25})
        torch.testing.assert_close(sample.chem, chemistry(parse_formula("NaK3")))
        table = "id,structure,formula,tc_k\nmix,cells/mixed.cif,NaK3,4\n"
        explicit, = self.load(table, "all")
        self.assertEqual(explicit.group, sample.group)
        self.assertEqual(explicit.system, "K-Na")
        self.load(table.replace("NaK3", "Na1.0001K3"), "gnn")
        for wrong in ("NaK2", "NaCl3"):
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.load(table.replace("NaK3", wrong), "gnn")

    def test_poscar(self):
        cell = "example\n1.0\n4 0 0\n0 4 0\n0 0 4\nNb\n1\nDirect\n0 0 0\n"
        for filename in ("POSCAR", "cell.vasp"):
            (self.root / filename).write_text(cell, encoding="utf-8")
            sample, = self.load(f"id,structure\na,{filename}\n", "gnn", False)
            self.assertEqual(sample.formula, "Nb")
            self.assertIsNone(sample.chem)
            self.assertEqual(sample.graph.x.shape, (1, 143))

    def test_shared_cell_with_rounded_formulas(self):
        cell = Structure(Lattice.cubic(4), [{"Na": 0.25, "K": 0.75}], [[0, 0, 0]])
        (self.root / "mix.cif").write_text(str(CifWriter(cell)), encoding="utf-8")
        table = "id,structure,formula,tc_k\na,mix.cif,NaK3,4\nb,mix.cif,Na1.0001K3,5\n"
        samples = self.load(table, "all")
        samples.extend(self.load("id,formula,tc_k\nc,Fe,0\nd,Zn,3\n"))
        self.assertNotEqual(samples[0].group, samples[1].group)
        for seed in range(10):
            parts = split_samples(samples, seed)
            self.assertTrue(any({"a", "b"} <= {s.uid for s in rows} for rows in parts.values()))

    def test_input_validation(self):
        for value in ("", "NA", "-1", "NaN", "Inf"):
            with self.assertRaisesRegex(ValueError, "id='a'.*tc_k"):
                self.load(f"id,formula,tc_k\na,Fe,{value}\n")
        for row in (
            "id,formula,tc_k\n",
            "id,formula\nA,Fe\n",
            "id,formula,formula,tc_k\nA,Fe,Fe,0\n",
            "id,formula,tc_k\nA,Fe,0\nA,Ti,0\n",
            "id,formula,tc_k\nA,Fe,3,4\n",
            "id,formula,tc_k\nA,Fe\n",
            "id,formula,tc_k\n,Fe,0\n",
            "id,formula,tc_k\nA,,0\n",
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.load(row)
        with self.assertRaisesRegex(ValueError, "missing.cif"):
            self.load("id,structure\na,missing.cif\n", "fusion", False)

    def test_group_splits(self):
        formulas = ["FeSe", "Se2Fe2", "FeSe2", "Li", "Nb", "Cu", "Sb", "Au", "W", "Ag", "Zn"]
        table = "id,formula,tc_k\n" + "".join(f"{i},{f},2\n" for i, f in enumerate(formulas))
        samples = self.load(table)
        self.assertEqual(samples[0].group, samples[1].group)
        self.assertNotEqual(samples[0].group, samples[2].group)
        self.assertEqual(samples[0].system, samples[2].system)
        for by in ("formula", "system"):
            first = split_samples(samples, seed=42, by=by)
            second = split_samples(samples[::-1], seed=42, by=by)
            self.assertEqual(set(first), {"train", "val", "test"})
            self.assertTrue(all(first.values()))
            self.assertEqual(sum(map(len, first.values())), len(samples))
            for name, rows in first.items():
                self.assertEqual({s.uid for s in rows}, {s.uid for s in second[name]})
            for key in ("group", "system") if by == "system" else ("group",):
                keys = [{getattr(s, key) for s in rows} for rows in first.values()]
                self.assertEqual(sum(map(len, keys)), len(set.union(*keys)))
                if key == "group" and by == "formula":
                    self.assertEqual(list(map(len, keys)), [8, 1, 1])
            with self.assertRaisesRegex(ValueError, "at least 3"):
                split_samples(samples[:3], seed=1, by=by)
