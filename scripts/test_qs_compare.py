import unittest

import numpy as np

from qs_compare import relative_l2, scalar_flux


class ScalarFluxTest(unittest.TestCase):
    def test_combines_domains_and_tasks_by_name(self):
        recorded = scalar_flux({
            "scalar_flux.0.0": np.array([[3.0]]),
            "scalar_flux.0.1": np.array([[4.0]]),
            "scalar_flux.1.0": np.array([[0.0], [0.0]]),
            "other": np.array([100.0]),
        })
        replay = {
            "scalar_flux.1.0": np.array([[1.0], [2.0]]),
            "scalar_flux.0.1": np.array([[6.0]]),
            "scalar_flux.0.0": np.array([[3.0]]),
        }
        self.assertAlmostEqual(relative_l2(recorded, replay), 3 / 5)

    def test_requires_annotations(self):
        with self.assertRaisesRegex(ValueError, "Re-record"):
            scalar_flux({"other": np.zeros(2)})

    def test_requires_matching_names_and_shapes(self):
        recorded = {"scalar_flux.0.0": np.ones((2, 3))}
        with self.assertRaisesRegex(ValueError, "names differ"):
            relative_l2(recorded, {"scalar_flux.0.1": np.ones((2, 3))})
        with self.assertRaisesRegex(ValueError, "shape differs"):
            relative_l2(recorded, {"scalar_flux.0.0": np.ones((3, 2))})

    def test_zero_reference(self):
        zeros = {"scalar_flux.0.0": np.zeros((2, 3))}
        with self.assertRaisesRegex(ValueError, "all zero"):
            relative_l2(zeros, zeros)
