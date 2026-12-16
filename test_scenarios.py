import unittest
import numpy as np
from report import calibration_table
from scenarios import default_counts


class ScenarioTest(unittest.TestCase):
    def test_degenerate_probabilities(self):
        self.assertTrue((default_counts([0, 1, 1], .4, paths=255) == 2).all())

    def test_invalid_parameters(self):
        for p, rho in [([1.2], 0), ([.2], 1), ([np.nan], .1), ([], .1)]:
            with self.assertRaises(ValueError):
                default_counts(p, rho)

    def test_marginals_and_dependence(self):
        p = np.linspace(.05, .35, 100)
        independent = default_counts(p, 0)
        linked = default_counts(p, .1)
        self.assertAlmostEqual(independent.mean(), p.sum(), delta=.2)
        self.assertAlmostEqual(linked.mean(), p.sum(), delta=.4)
        self.assertAlmostEqual(independent.var(), (p * (1-p)).sum(), delta=.8)
        self.assertGreater(linked.std(), independent.std())

    def test_deciles_preserve_counts(self):
        y = np.arange(103) % 2
        table = calibration_table(y, np.linspace(.9, .1, len(y)))
        self.assertEqual(table.records.sum(), len(y))
        self.assertTrue(table.mean_probability.is_monotonic_increasing)
        self.assertAlmostEqual(table.records @ table.observed_rate, y.sum())
