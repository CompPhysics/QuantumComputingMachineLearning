"""Short cross-checks for the first report and the files passed to the second."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import preparations as p
from dmrg_models import exact, make_model
from families import NAMES


class PreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only restrict the selection. The actual DMRG, ED and checks all run.
        mask = p.labels()
        mask[mask == "train"] = "validation"
        mask[p.ANCHOR] = "train"
        with patch.object(p, "labels", return_value=mask):
            cls.bank = {(name, d): p.prepare(name, d) for name in NAMES for d in p.CAPS}
        # Chapter 3 uses independent sector matrices from common/models.py.
        cls.control = {name: exact(make_model(name, 4 if name == "hubbard" else 8))
                       for name in NAMES}

    def test_product_registers(self):
        for name, bits in (("pairing", "11110000"), ("heisenberg", "01010101"),
                           ("hubbard", "10011001")):
            start = np.zeros(256)
            start[int(bits, 2)] = 1.
            np.testing.assert_array_equal(p.product(name), start)

    def test_response_matches_independent_string_scores(self):
        for name, (_, state) in self.control.items():
            scores = []
            for i in range(256):
                s = format(i, "08b")
                if name == "pairing":
                    scores.append(s[-4:].count("1") / 4)
                elif name == "heisenberg":
                    scores.append(sum(s[j] != s[j-1] for j in range(8)) / 8)
                else:
                    scores.append(sum(s[j:j+2] == "11" for j in range(0, 8, 2)) / 2)
            expected = abs(state)**2 @ scores
            np.testing.assert_allclose(p.response_check(name), [expected, expected],
                                       rtol=0, atol=1.e-8)
        for step in (0., -1., np.inf):
            with self.assertRaises(ValueError):
                p.response_check("pairing", step)

    def test_ground_state_and_gap_bound(self):
        for (name, d), src in self.bank.items():
            with self.subTest(model=name, cap=d):
                i = src.at()
                self.assertTrue(src.converged[i])
                self.assertEqual(src.sweeps[i] == 0, d == 0)
                e0, ground = self.control[name]
                overlap = abs(np.vdot(ground, src.states[i]))**2
                self.assertAlmostEqual(src.fidelity[i], overlap, places=11)
                self.assertGreater(src.gap[i], 0.)
                self.assertGreaterEqual(src.energy[i] - e0 + 1.e-10,
                                        src.gap[i] * (1-overlap))
                if d in (0, 16):
                    self.assertAlmostEqual(src.energy[i], e0, places=10)
                    self.assertAlmostEqual(overlap, 1., places=10)
                    self.assertLess(src.variance[i], 1.e-15)
                # Restrict by particle numbers directly, independently of sector().
                for j in np.flatnonzero(abs(src.states[i]) > 1.e-12):
                    s = format(j, "08b")
                    self.assertEqual(s.count("1"), 4)
                    if name == "hubbard":
                        self.assertEqual(s[::2].count("1"), 2)

    def test_bond_caps_and_single_cut_bound(self):
        for (name, d), src in self.bank.items():
            if d == 0:
                continue
            _, ground = self.control[name]
            tails = p.cut_losses(name, ground, d)
            self.assertEqual(len(tails), 3 if name == "hubbard" else 7)
            self.assertLessEqual(max(tails), 1 - src.fidelity[0] + 1.e-10)
            np.testing.assert_allclose(p.cut_losses(name, src.states[0], d), 0., atol=1.e-15)

    def test_hubbard_stable_energy_is_not_an_eigenstate(self):
        src = self.bank["hubbard", 2]
        x = src.states[0]
        # Every occupied configuration has one particle per site. Nearest-neighbor
        # hopping sends the state entirely into the one-doublon subspace.
        count = np.array([sum(s[j:j+2] == "11" for j in range(0, 8, 2))
                          for s in map("{:08b}".format, range(256))])
        hx = p.matrix(make_model("hubbard", 4).mpo) @ x
        np.testing.assert_allclose(x[count != 0], 0., atol=1.e-12)
        np.testing.assert_allclose(hx[count != 1], 0., atol=1.e-12)
        self.assertAlmostEqual(float(hx @ hx), 8.)
        self.assertAlmostEqual(src.energy[0], 0.)
        self.assertAlmostEqual(src.variance[0], 8.)
        self.assertTrue(src.converged[0])

    def test_loader_preserves_approximate_input(self):
        for name in NAMES:
            self.assertLess(self.bank[name, 4].fidelity[0], 1.-1.e-6)
            np.testing.assert_allclose(p.check_loader(name, 4), [0., 0.], atol=1.e-11)

    def test_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "states.npz"
            for name in NAMES:
                src = self.bank[name, 4]
                src.save(path)
                restored = p.Source.load(path)
                for field, value in vars(src).items():
                    np.testing.assert_array_equal(getattr(restored, field), value)
                self.assertEqual(restored.at(), 0)
                with self.assertRaises(ValueError):
                    restored.at(32)

    def test_corrupt_archives(self):
        src = self.bank["pairing", 4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "states.npz"
            for broken in (replace(src, variance=src.variance + .1),
                           replace(src, states=np.eye(1, 256)),
                           replace(src, labels=np.array(["gap"])),
                           replace(src, index=np.array([81]))):
                broken.save(path)
                with self.assertRaises((AssertionError, ValueError)):
                    p.Source.load(path)

    def test_invalid_preparations(self):
        for cap in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                p.prepare("heisenberg", cap)
        with self.assertRaises(ValueError):
            p.prepare("hubbard", 4, "unseen")


if __name__ == "__main__":
    unittest.main()
