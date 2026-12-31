import csv
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Lattice, Structure

from examples.make_demo import make_demo
from tcfusion.__main__ import main
from tcfusion.chemistry import chemistry
from tcfusion.engine import Config, metrics, predict_csv, train_csv
from tcfusion.graph import batch_graphs, build_graph
from tcfusion.models import MODES, TcRegressor, to_kelvin


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ModelsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.cell = Structure(Lattice.cubic(3.5), ["Li", "F"], [[0] * 3, [0.5] * 3])
        self.graph = build_graph(self.cell)
        self.chem = chemistry({"Li": 1, "F": 1})[None]

    def test_branches_and_gradients(self):
        for mode, count in zip(MODES, (19313, 31761, 50945)):
            model = TcRegressor(mode)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            model(self.graph, self.chem).sum().backward()
            self.assertEqual(hasattr(model, "convs"), mode != "mlp")
            self.assertEqual(hasattr(model, "chem"), mode != "gnn")
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            if mode != "gnn":
                self.assertGreater(model.chem[0].weight.grad.abs().sum().item(), 0)
            if mode != "mlp":
                self.assertGreater(model.convs[0].fc.weight.grad.abs().sum().item(), 0)

    def test_cell_replication_and_batch_invariance(self):
        larger = self.cell * (2, 1, 1)
        batch = batch_graphs([self.graph, build_graph(larger)])
        for mode in MODES:
            model = TcRegressor(mode).eval()
            single = model(self.graph, self.chem)
            together = model(batch, self.chem.repeat(2, 1))
            torch.testing.assert_close(together, single.expand(2), atol=2e-5, rtol=1e-5)

    def test_target_round_trip_and_constant_labels(self):
        target = torch.tensor([0.0, 0.8, 20.0, 140.0])
        torch.testing.assert_close(to_kelvin(torch.asinh(target / 15)), target)
        self.assertEqual(to_kelvin(torch.tensor(-1.0)).item(), 0)
        self.assertIsNone(metrics(np.ones(3), np.zeros(3))["r2"])

    def test_reject_bad_parameters_and_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.npz"
            model = TcRegressor("fusion")
            with self.assertRaises(ValueError):
                model(chem=self.chem)
            with self.assertRaises(ValueError):
                model(self.graph, self.chem.repeat(2, 1))
            with torch.no_grad():
                model.read[0].weight[0, 0] = torch.nan
            model.save(path)
            with self.assertRaisesRegex(ValueError, "Invalid parameter"):
                TcRegressor.load(path)


class PipelineTest(unittest.TestCase):
    def test_three_models_and_formula_only_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            demo, out = root / "demo", root / "out"
            make_demo(demo)
            main(["train", "--data", str(demo / "train.csv"), "--out", str(out),
                  "--epochs", "3", "--batch-size", "7", "--threads", "1"])
            splits = rows(out / "split.csv")
            self.assertEqual(len(splits), 32)
            self.assertEqual(len({r["split"] for r in splits if r["formula"] == "LiF"}), 1)
            test_ids = {r["id"] for r in splits if r["split"] == "test"}
            for name in MODES:
                self.assertEqual({r["id"] for r in rows(out / name / "test.csv")}, test_ids)
                self.assertEqual(len(rows(out / name / "history.csv")), 3)

            checkpoints = [out / name / "model.npz" for name in MODES]
            path = out / "pred.csv"
            cfg = Config(epochs=2, batch_size=3)
            predict_csv(demo / "query.csv", checkpoints, path, cfg)
            pred = rows(path)
            self.assertEqual(len(pred), 4)
            for name in MODES:
                values = [float(r[f"{name}_tc_k"]) for r in pred]
                self.assertTrue(all(math.isfinite(x) and x >= 0 for x in values))
                if name == "mlp":
                    self.assertAlmostEqual(values[1], values[2], places=4)
                else:
                    self.assertNotAlmostEqual(values[1], values[2], places=4)
            predict_csv(demo / "formulas.csv", [checkpoints[1]], out / "mlp.csv", cfg)
            for a, b in zip(pred, rows(out / "mlp.csv"), strict=True):
                self.assertEqual(a["id"], b["id"])
                self.assertEqual(a["mlp_tc_k"], b["mlp_tc_k"])
            with self.assertRaises(FileExistsError):
                predict_csv(demo / "query.csv", checkpoints, path, cfg)
            with self.assertRaises(FileExistsError):
                train_csv(demo / "train.csv", "all", out, cfg)

    def test_mlp_training_and_ensemble(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "table.csv"
            path.write_text("id,formula,tc_k\na,V,0\nb,LiF,12\nc,Zn,24\nd,FeSe,3\n", encoding="utf-8")
            cfg = Config(epochs=2, split_by="system")
            train_csv(path, "mlp", root / "trial", cfg)
            first = root / "trial/mlp/model.npz"
            second = root / "second.npz"
            TcRegressor("mlp").save(second)
            def estimates(files, output):
                predict_csv(path, files, root / output, cfg)
                return np.array([float(r["mlp_tc_k"]) for r in rows(root / output)])

            a = estimates([first], "first.csv")
            b = estimates([second], "second.csv")
            both = estimates([first, second], "both.csv")
            np.testing.assert_allclose(both, (a + b) / 2)
