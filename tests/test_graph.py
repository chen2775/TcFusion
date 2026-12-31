import unittest

import numpy as np
import torch
from pymatgen.core import Lattice, Structure

from tcfusion.graph import batch_graphs, build_graph


def primitive():
    return Structure(Lattice.cubic(4), ["Nb"], [[0, 0, 0]])


def mixed_site(x=0.125):
    return Structure(
        Lattice.cubic(8),
        [{"La": 0.25, "Sr": 0.5}, "O"],
        [[x, 0, 0], [0.875, 0, 0]],
    )


class TestGraph(unittest.TestCase):
    def test_periodic_self_images(self):
        graph = build_graph(primitive())
        self.assertEqual(graph.x.shape, (1, 143))
        self.assertEqual(graph.edge.shape, (6, 3))
        self.assertEqual(graph.src.tolist(), [0] * 6)
        self.assertEqual(graph.dst.tolist(), [0] * 6)
        np.testing.assert_allclose(graph.x[0, -5:], [1, 4 / 3, 0.6, 1, 4 / 3])
        kernel = np.exp(-0.5 * ((4 - np.array([2, 3.15, 4.45])) / 0.48) ** 2)
        expected = kernel / (6 * kernel + 0.5)
        np.testing.assert_allclose(graph.edge, np.tile(expected, (6, 1)))

    def test_mixed_species_and_vacancies(self):
        graph = build_graph(mixed_site())
        np.testing.assert_allclose(graph.weight, [3 / 7, 4 / 7])
        np.testing.assert_allclose(graph.x[0, [56, 37]], [0.75, 1.5])
        np.testing.assert_allclose(graph.x[:, -5], [0.75, 1])
        np.testing.assert_allclose(graph.x[:, -3], [0.1, 0.075])
        # The source occupancy controls the coefficient on the 2 Å edge.
        order = graph.dst.argsort()
        np.testing.assert_allclose(graph.edge[order, 0], [1 / 1.5, 0.75 / 1.25])

    def test_wrapping(self):
        wrapped = build_graph(mixed_site())
        translated = build_graph(mixed_site(1.125))
        torch.testing.assert_close(wrapped.x, translated.x)
        torch.testing.assert_close(wrapped.edge, translated.edge)
        np.testing.assert_allclose(wrapped.x[:, -4] * 3, [2, 2])

    def test_disjoint_batch(self):
        a, b = build_graph(primitive()), build_graph(mixed_site())
        batch = batch_graphs([a, b]).to("cpu")
        self.assertEqual(batch.n_graphs, 2)
        self.assertEqual(batch.owner.tolist(), [0, 1, 1])
        torch.testing.assert_close(batch.owner[batch.src], batch.owner[batch.dst])
        torch.testing.assert_close(batch.src[6:], b.src + 1)
        torch.testing.assert_close(batch.dst[6:], b.dst + 1)
        sums = torch.zeros(2).index_add_(0, batch.owner, batch.weight)
        torch.testing.assert_close(sums, torch.ones(2))
        with self.assertRaises(ValueError):
            batch_graphs([])

    def test_invalid_neighborhoods(self):
        isolated = Structure(Lattice.cubic(8), ["Nb"], [[0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "no neighbors"):
            build_graph(isolated)
        with self.assertRaisesRegex(ValueError, "closer"):
            build_graph(mixed_site(0.875))
        with self.assertRaisesRegex(ValueError, "Unknown element"):
            build_graph(Structure(Lattice.cubic(4), ["X"], [[0, 0, 0]]))
