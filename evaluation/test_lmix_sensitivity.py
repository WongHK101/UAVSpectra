"""Run from evaluation/: python -m unittest test_lmix_sensitivity"""
import csv
import unittest

import numpy as np
from scipy.special import ndtri

from lmix_sensitivity import DATA, DEFAULT, SETTINGS, quantile_depth, replay


class TestSensitivity(unittest.TestCase):
    def test_quantiles_beyond_component_centres(self):
        # A bracket based on the means alone would return 4 for both tails.
        for q in (0.40, 0.50, 0.60):
            z = quantile_depth(np.array([4.]), np.array([2.]), np.array([.35]), np.array([0, 1]), q)
            self.assertAlmostEqual(z[0], 4 + 2 * ndtri(q))

    def test_checkpoint_replay(self):
        self.assertEqual(len(SETTINGS), 9)
        self.assertTrue(all(v == DEFAULT[0] or q == DEFAULT[1] for v, q in SETTINGS))
        with np.load(DATA / "rays.npz", allow_pickle=False) as archive:
            actual = replay(dict(archive))
        for name, size in (("summary", 108), ("points", 432), ("observations", 6372)):
            with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as f:
                expected = list(csv.DictReader(f))
            keys = ["scene", "configuration", "lambda_px2", "q"]
            if name != "summary":
                keys.append("point")
            if name == "observations":
                keys.append("observation")

            def key(row):
                return tuple(str(row[k]) for k in keys)

            reference = {key(row): row for row in expected}
            self.assertEqual(len(actual[name]), size)
            self.assertEqual(len(reference), size)
            self.assertEqual({key(row) for row in actual[name]}, set(reference))
            numeric = [k for k in expected[0] if k not in keys and k != "main_rank"]
            if name == "summary":
                for row in actual[name]:
                    self.assertEqual(str(row["main_rank"]), reference[key(row)]["main_rank"])
            np.testing.assert_allclose(
                [[r[k] for k in numeric] for r in actual[name]],
                [[float(reference[key(r)][k]) for k in numeric] for r in actual[name]],
                rtol=0, atol=1e-7,
            )
