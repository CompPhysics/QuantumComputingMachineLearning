"""Cross-chapter checks. All generated data live in a temporary directory."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import project_learning as learning
import project_states as states
import run_project as run


class PhysicsTests(unittest.TestCase):
    def test_vacuum_and_two_excitation_amplitudes(self):
        chi = .84
        _, block = states.check_conventions(chi)
        vacuum = np.eye(1, 256)[0]
        expected = -4 * vacuum
        for i in range(8):
            for j in range(i):
                expected[2**i + 2**j] = -chi / 7
        np.testing.assert_allclose(states.action(vacuum, chi), expected)
        np.testing.assert_allclose(block[:, 0], [-4, -chi*np.sqrt(28)/7, 0, 0, 0])
        np.testing.assert_allclose(states.check_loader(), [0, 0], atol=1.e-12)

    def test_known_coupling_uses_end_secants(self):
        pred = learning.known_coupling([0, 1, 3], [1, 3, 5], [-1, .25, 2, 3, 5])
        np.testing.assert_allclose(pred, [-1, 1.5, 4, 5, 7])
        with self.assertRaises(ValueError):
            learning.known_coupling([0, 0], [1, 2], [.25])

    def test_full_string_uncertainty(self):
        shots, chi = 400, 1.26
        psi = np.eye(1, 256)[0]
        result = states.energy_shots(psi, chi, shots)
        self.assertEqual(result["copies"], 3 * shots)
        self.assertAlmostEqual(result["mean"], -4)
        # X and Y each have 28 uncorrelated unit-variance pair scores here.
        self.assertAlmostEqual(result["expected_se"]**2, 56 * (chi/14)**2 / shots)
        # The eight Z outcomes are perfectly correlated for this cat state.
        psi[[0, -1]] = 1 / np.sqrt(2)
        cat = states.energy_shots(psi, 0, shots)
        self.assertAlmostEqual(cat["expected_se"], 4 / np.sqrt(shots))
        self.assertAlmostEqual(cat["se"]**2, (16 - cat["estimate"]**2)/(shots - 1))
        with self.assertRaises(ValueError):
            states.energy_shots(psi, shots=1)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.train = run.make_training(cls.out)
        cls.val = run.sources("validation")
        with patch.object(run, "sources", return_value=cls.val) as request:
            cls.plan, cls.metrics = run.fit_stage(cls.out)
            request.assert_called_once_with("validation")

    def test_training_data_round_trip(self):
        loaded = run.load_training(self.out)
        for d, source in loaded.items():
            for key, value in vars(self.train[d]).items():
                np.testing.assert_array_equal(getattr(source, key), value)
            self.assertEqual(source.index[source.at()], 48)
            self.assertEqual(len(source.index), 26)
            with self.assertRaises(ValueError):
                source.at(1.08)
        np.testing.assert_allclose(loaded[0].variance, 0., atol=1.e-20)
        np.testing.assert_allclose(loaded[0].fidelity, 1., atol=1.e-12)

    def test_shared_anchor(self):
        rows, clocks, filters, mesh = run.physics(self.out, self.train)
        self.assertEqual(list(map(len, [rows, clocks, filters, mesh])), [4, 24, 12, 5])
        energies = {f"D={d}" if d else "exact": s.energy[s.at()]
                    for d, s in self.train.items()}
        energies["product"] = -4.
        for row in rows:
            self.assertAlmostEqual(row["initial"], energies[row["source"]])
            self.assertLessEqual(row["optimized"], row["initial"] + 1.e-11)
            self.assertAlmostEqual(row["mean"], row["optimized"])

    def test_encoder_bound_and_postselection(self):
        for (d, k), enc in self.plan.encoders.items():
            x = self.train[d].states
            tail = np.linalg.eigvalsh(x @ x.T / len(x))[:-k].sum()
            self.assertAlmostEqual(enc.bound, tail, places=12)
            self.assertGreaterEqual(enc.loss, tail - 1.e-12)
        enc = learning.Encoder(np.eye(256, 2), 0., 0.)
        x = np.eye(256)[[0, 255]]
        loss, shift = enc.evaluate(np.array([(x[0]+x[1])/np.sqrt(2), x[1]]))
        np.testing.assert_allclose(loss, [.5, 1.])
        self.assertAlmostEqual(shift[0], .5)
        self.assertTrue(np.isnan(shift[1]))

    def test_validation_choice_and_abstention(self):
        self.assertEqual(self.plan.selected, (4, 2))
        self.assertEqual(learning.select(self.train, self.val, tolerance=1).selected, (2, 2))
        strict = learning.select(self.train, self.val, tolerance=1.e-7)
        self.assertIsNone(strict.selected)
        # The exact control would pass but is ineligible for selection.
        self.assertTrue(any(v["D"] == 0 and v["exact_validation"] < 1.e-7
                            for v in strict.validation))
        with self.assertRaises(ValueError):
            learning.select(self.train, self.train)

    def test_validation_rmse_and_copy_budget(self):
        truth = abs(self.val[0].states)**2 @ states.UP
        for row in self.metrics:
            d = row["D"]
            for name, fit in self.plan.kernels[d].items():
                key = "finite_shots" if name == "finite" else name
                self.assertAlmostEqual(row[key], fit.validation_rmse, places=11)
            p = abs(self.val[d].states)**2
            mean = p @ states.UP
            var = p @ states.UP**2 - mean**2
            expected = np.mean((mean-truth)**2 + var/26000)
            self.assertAlmostEqual(row["direct_shots"]**2, expected, places=13)

    def test_frozen_scoring(self):
        frozen = run.load_plan(self.out)
        self.assertEqual(frozen.selected, self.plan.selected)
        for key, enc in self.plan.encoders.items():
            np.testing.assert_array_equal(frozen.encoders[key].basis, enc.basis)
        with patch.object(learning, "fit_kernel", side_effect=AssertionError), \
                patch.object(learning, "fit_encoder", side_effect=AssertionError):
            reg, enc = run.evaluate(self.out)
        self.assertEqual(len(reg), 9)
        self.assertEqual(len(enc), 18)
        self.assertCountEqual([v["split"] for v in enc if v["selected"]], run.TESTS)
        for row in reg:
            if row["D"] == 0:
                self.assertAlmostEqual(row["direct"], 0.)

    def test_frozen_fit_detects_changed_training(self):
        train = run.load_training(self.out)
        train[2].states *= -1
        with patch.object(run, "load_training", return_value=train):
            with self.assertRaisesRegex(ValueError, "Training data changed"):
                run.evaluate(self.out)

    def test_changed_decision_rejected(self):
        path = self.out / "choices.json"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        path.write_text(json.dumps(dict(json.loads(original), per_pair=10)))
        with self.assertRaises(ValueError):
            run.load_plan(self.out)


if __name__ == "__main__":
    unittest.main()
