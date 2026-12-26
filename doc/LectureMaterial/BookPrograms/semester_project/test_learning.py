"""Tests for prediction, compression and frozen decisions in all three projects."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import learning as lab
from families import diagonal, NAMES
from preparations import prepare


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Supply exact controls as two synthetic preparations to test tie breaking
        # independently of any particular DMRG solver or bond cap.
        cls.banks = {}
        for name in NAMES:
            for part in ("train", "validation"):
                exact = prepare(name, 0, part)
                cls.banks[name, part] = {d: replace(exact, cap=d) for d in (0, 5, 9)}
        cls.train = cls.banks["hubbard", "train"]
        cls.val = cls.banks["hubbard", "validation"]
        cls.plan = lab.select(cls.train, cls.val, per_pair=537)

    def test_end_secants(self):
        pred = lab.known_parameter([1, 3, 4], [1, 2, 6], [0, 1.5, 3.5, 5])
        np.testing.assert_allclose(pred, [.5, 1.25, 4, 10])
        with self.assertRaises(ValueError):
            lab.known_parameter([1, 1], [1, 2], [2])

    def test_observable_and_direct_shots(self):
        for name in NAMES:
            tr, val = self.banks[name, "train"], self.banks[name, "validation"]
            plan = lab.select(tr, val)
            rows, _ = lab.score(plan, val, "validation")
            p, q = val[0].states**2, diagonal(name)
            truth = p @ q
            variance = p @ q**2 - truth**2
            for row in rows:
                self.assertAlmostEqual(row["direct"], 0.)
                self.assertAlmostEqual(row["direct_shots"]**2, variance.mean()/26000)
                for key in ("linear", "ideal", "finite"):
                    fit = plan.kernels[row["D"]][key]
                    metric = "finite_shots" if key == "finite" else key
                    self.assertAlmostEqual(row[metric], fit.validation_rmse, places=11)

    def test_mean_rejection_bound_and_internal_width(self):
        for name in NAMES:
            x = self.banks[name, "train"][0].states
            for k in (2, 4):
                enc = lab.fit_encoder(name, x, k)
                tail = np.linalg.eigvalsh(x @ x.T/len(x))[:-k].sum()
                self.assertAlmostEqual(enc.bound, tail)
                self.assertGreaterEqual(enc.loss, tail - 1.e-11)
                self.assertAlmostEqual(enc.loss, enc.evaluate(x)[0].mean())
        x = self.train[0].states
        self.assertGreater(lab.fit_encoder("hubbard", x, 2, 8).loss, .08)
        self.assertLess(lab.fit_encoder("hubbard", x, 2, 16).loss, .001)

    def test_conditioned_decode_and_sector_leakage(self):
        # Mix a physical Hubbard string with a fully occupied off-sector string.
        # The latter's clipped score is 1, despite having four doublons.
        a, b, c = np.eye(256)[[0b10100101, 255, 0b01011010]]
        basis = np.column_stack(((a+b)/np.sqrt(2), np.eye(256)[0]))
        loss, shift, spill = lab.Encoder("hubbard", basis, 0, 0).evaluate([a, c])
        np.testing.assert_allclose(loss, [.5, 1.])
        self.assertAlmostEqual(shift[0], .5)
        self.assertAlmostEqual(spill[0], .5)
        self.assertTrue(np.isnan(shift[1]) and np.isnan(spill[1]))

    def test_selection_and_underdetermined_latent_space(self):
        self.assertEqual(self.plan.selected, (5, 2))
        strict = lab.select(self.train, self.val, tolerance=1.e-7)
        self.assertTrue(all(r["rank"] == 3 for r in strict.validation))
        self.assertTrue(any(r["D"] and r["exact_validation"] < 1.e-7
                            for r in strict.validation))
        # Every K=4 model fits within tolerance but has an arbitrary direction.
        self.assertIsNone(strict.selected)
        with self.assertRaises(ValueError):
            lab.select(self.train, self.train)
        with self.assertRaises(ValueError):
            lab.select(self.train, self.banks["pairing", "validation"])

    def test_frozen_round_trip_does_not_fit(self):
        with TemporaryDirectory() as tmp:
            lab.save_plan(self.plan, tmp)
            with patch.object(lab, "fit_kernel", side_effect=AssertionError), \
                    patch.object(lab, "fit_encoder", side_effect=AssertionError):
                frozen = lab.load_plan(tmp)
                lab.verify_training(frozen, self.train)
                self.assertEqual(frozen.selected, self.plan.selected)
                self.assertEqual(frozen.validation, self.plan.validation)
                self.assertEqual(frozen.per_pair, 537)
                self.assertEqual(lab.score(frozen, self.val, "validation"),
                                 lab.score(self.plan, self.val, "validation"))
            altered = dict(self.train)
            altered[5] = replace(altered[5], states=-altered[5].states)
            with self.assertRaisesRegex(ValueError, "Training data changed"):
                lab.verify_training(frozen, altered)
            (Path(tmp)/"choices.json").write_text("{}")
            with self.assertRaises(ValueError):
                lab.load_plan(tmp)


if __name__ == "__main__":
    unittest.main()
