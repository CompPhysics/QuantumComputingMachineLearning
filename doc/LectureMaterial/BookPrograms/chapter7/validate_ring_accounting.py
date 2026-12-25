"""Independent checks of ring measurement budgets and the shared estimators.

From this directory run python3 validate_ring_accounting.py. These tests
use short batches of complete experiments. They count actual live rodeo
probes and reconstruct the clock by direct time summation.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import energy_benchmark as bench
import ring_comparison as rings


SPIN, ELECTRON = "Heisenberg", "Hubbard"
TAU = 2*np.pi/14
TRIALS = 4
# Derived independently from the circuits, including reference preparation.
REFERENCE = {SPIN: 2, ELECTRON: 3 + 2*4*2}
CONTROL = {SPIN: 6*3*4, ELECTRON: 8*2*4 + 2*4*4}
BRANCH = {SPIN: 0., ELECTRON: 4.}
SMALL = dict(trials=TRIALS, seed=73, bits=5, repeats=3, substeps=6,
             samples=11, quadrature_shots=2, probes=3, duration=1.75,
             slices=13, schedule=(13, 27), readout=67)


class ProbeLog:
    """Capture how many probes were actually measured before each decision."""

    def __init__(self, stream):
        self.stream = stream
        self.live = []

    def binomial(self, n, p):
        self.live.append(n.sum(axis=1))
        return self.stream.binomial(n, p)

    def random(self, size):
        return self.stream.random(size)


class Budgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.small = {name: rings.run(name, **SMALL) for name in (SPIN, ELECTRON)}
        cls.standard = {(name, follow): rings.run(name, follow, trials=TRIALS)
                        for name in (SPIN, ELECTRON) for follow in (False, True)}

    def test_fourier_quadratures(self):
        for name, data in self.small.items():
            x = data["Fourier"]
            # k=0 is exact. The other ten times each cost four shots.
            shots = 10*2*2
            intervals = sum(range(1, 11))*2*2
            self.assertEqual(x["shots"], shots)
            self.assertEqual(x["steps"], 6*intervals)
            self.assertAlmostEqual(x["controlled_time"], intervals*TAU)
            self.assertEqual(x["cnots"], 6*intervals*CONTROL[name] + shots*REFERENCE[name])
            self.assertEqual(x["max_cnots"], 10*6*CONTROL[name] + REFERENCE[name])
            assert_allclose(x["grid"], np.linspace(-3., -1., 2001))

    def test_phase_estimation_overhead_and_time(self):
        for name, data in self.small.items():
            x = data["QPE"]
            intervals = 1+2+4+8+16
            inverse_qft = 2*(1+2+3+4)
            single = REFERENCE[name] + CONTROL[name]*intervals*6 + inverse_qft
            self.assertEqual(x["shots"], 3)
            self.assertEqual(x["qft_cnots"], 3*inverse_qft)
            self.assertEqual(x["max_cnots"], single)
            self.assertEqual(x["cnots"], 3*single)
            self.assertAlmostEqual(x["controlled_time"], 3*intervals*TAU)

    def test_signed_clock_by_direct_summation(self):
        for name, data in self.small.items():
            model = rings.MODELS[name]
            x = data["QPE"]
            energies = BRANCH[name] - 14*np.r_[0:16, -16:0]/32
            assert_array_equal(x["grid"], energies)
            power = np.linalg.matrix_power(model.step(TAU/6), 6)
            history = np.array([np.linalg.matrix_power(power, k) @ model.REF for k in range(32)])
            amplitudes = np.exp(1j*TAU*np.outer(energies, np.arange(32))) @ history / 32
            assert_allclose(x["prob"], np.sum(abs(amplitudes)**2, axis=1), atol=1.e-12)
            self.assertAlmostEqual(sum(x["prob"]), 1.)

    def test_early_rejections_and_longest_probe(self):
        for name, data in self.small.items():
            x = data["Rodeo"]
            stream = np.random.default_rng(np.random.SeedSequence(73).spawn(7)[2])
            log = ProbeLog(stream)
            replay = rings.PROTOCOLS[name].scan(TRIALS, log, probes=3, substeps=6)
            assert_array_equal(x["energy"], replay["energy"])
            assert_array_equal(x["cnots"], replay["cnots"])
            assert_allclose(replay["time"], x["controlled_time"])
            # Segment the measured batches by successive scan stages. The
            # rejecting measurement contributes even if no probe survives.
            stages = np.split(np.asarray(log.live), [4, 10, 18])
            self.assertEqual([len(stage) for stage in stages], [4, 6, 8, 10])
            count = sum(stage[0] for stage in stages)
            assert_array_equal(x["shots"], count)
            assert_array_equal(x["cycles"], np.sum(log.live, axis=0))
            self.assertEqual(count[0], 3*sum(len(t["energies"]) for t in x["trace"]))
            self.assertEqual(x["accepted"][0], sum(sum(t["counts"]) for t in x["trace"]))
            elapsed = sum((2**np.arange(len(s))) @ s for s in stages)
            unpruned = sum((2**len(s)-1)*s[0] for s in stages)
            self.assertTrue(np.all(elapsed < unpruned))
            longest = np.max([2**np.count_nonzero(s, axis=0)-1 for s in stages], axis=0)
            assert_array_equal(x["steps"], 6*elapsed)
            assert_array_equal(x["max_steps"], 6*longest)
            assert_array_equal(x["cnots"], 6*elapsed*CONTROL[name] + count*REFERENCE[name])
            assert_array_equal(x["max_cnots"], 6*longest*CONTROL[name] + REFERENCE[name])
            assert_allclose(x["controlled_time"], TAU*elapsed)
            assert_allclose(x["time"], TAU*elapsed)

    def test_path_costs_and_basis_changes(self):
        for name, data in self.small.items():
            for path in ("Ramp", "Growth"):
                x = data[path]
                if name == SPIN:
                    seed = 0 if path == "Ramp" else 2
                    cost = 13*6*3 + seed
                    changes = [0, 0, 0]
                else:
                    seed = 19 if path == "Ramp" else 2*3
                    cost = 13*(8*2 + 2*4*2) + seed
                    changes = [0, 4*2, 4*2]
                self.assertEqual(x["shots"], 3*67)
                self.assertEqual(x["cnots"], 67*sum(cost+b for b in changes))
                self.assertEqual(x["max_cnots"], cost+max(changes))
                self.assertEqual(x["ramp_time"], 1.75*3*67)
                self.assertEqual(x["controlled_time"], 0.)

    def test_training_paid_separately_from_readout(self):
        for name, data in self.small.items():
            x = data["VQE"]
            if name == SPIN:
                evaluations, cost, changes = 2*3, 2+4*3, [0, 0, 0]
            else:
                evaluations, cost, changes = 4*5, 19+2*(8*2+4*2), [0, 8, 8]
            train = evaluations*(13+27)
            self.assertEqual(x["training"], 3*train)
            self.assertEqual(x["shots"], 3*(train+67))
            self.assertEqual(x["cnots"], (train+67)*sum(cost+b for b in changes))
            self.assertEqual(x["max_cnots"], cost+max(changes))
            self.assertEqual(x["controlled_time"], 0.)
            self.assertEqual(x["ramp_time"], 0.)
            changed = rings.run(name, **dict(SMALL, readout=83))["VQE"]
            assert_array_equal(changed["states"], x["states"])
            self.assertEqual(changed["cnots"]-x["cnots"], 16*(3*cost+sum(changes)))

    def test_original_and_follow_up_budgets(self):
        for (name, follow), data in self.standard.items():
            m = 16 if follow and name == ELECTRON else 8
            shots = 800_000 if follow and name == ELECTRON else 200_000
            repeats = 25 if follow and name == SPIN else 9
            duration, slices = (20, 160) if follow else (5, 40)
            self.assertEqual(data["QPE"]["shots"], repeats)
            self.assertEqual(data["QPE"]["steps"], repeats*1023*m)
            self.assertEqual(data["Fourier"]["shots"], 2*4*127)
            self.assertEqual(data["Fourier"]["steps"], 2*4*m*sum(range(1, 128)))
            scan = data["Rodeo"]
            self.assertEqual(scan["shots"][0], 8*sum(len(t["energies"]) for t in scan["trace"]))
            assert_allclose(scan["controlled_time"], scan["steps"]*TAU/m)
            self.assertEqual(data["VQE"]["shots"]-data["VQE"]["training"], 3*shots)
            for path in ("Ramp", "Growth"):
                self.assertEqual(data[path]["ramp_time"], 3*shots*duration)
                self.assertEqual(data[path]["shots"], 3*shots)
                expected = slices*(18 if name == SPIN else 32)
                if path == "Growth":
                    expected += 2 if name == SPIN else 6
                elif name == ELECTRON:
                    expected += 19
                self.assertEqual(data[path]["max_cnots"], expected+(8 if name == ELECTRON else 0))

    def test_follow_up_seed_and_explicit_overrides(self):
        for name in (SPIN, ELECTRON):
            follow = rings.run(name, follow_up=True, **SMALL)
            for method in self.small[name]:
                assert_array_equal(follow[method]["energy"], self.small[name][method]["energy"])
            for updated in (False, True):
                standard = self.standard[name, updated]
                rows = rings.summary(name, updated, rings.score(name, standard))
                seed = 20261224 + int(updated)
                self.assertTrue(all(r["seed"] == seed and r["model"] == name for r in rows))
                replay = rings.run(name, updated, trials=TRIALS, seed=seed)
                for method in standard:
                    assert_array_equal(standard[method]["energy"], replay[method]["energy"])

    def test_trial_csv_aggregates(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, data in self.small.items():
                rows = rings.score(name, data)
                bench.write_csv(rows, folder/"rows.csv")
                bench.write_trials(data, folder/"trials.csv", rings.MODELS[name].H)
                with (folder/"rows.csv").open(newline="") as f:
                    summary = list(csv.DictReader(f))
                with (folder/"trials.csv").open(newline="") as f:
                    raw = list(csv.DictReader(f))
                self.assertEqual(len(summary), 6)
                self.assertEqual(len(raw), 6*TRIALS)
                for row in summary:
                    group = [item for item in raw if item["method"] == row["method"]]
                    self.assertEqual([int(item["trial"]) for item in group], list(range(1, TRIALS+1)))
                    self.assertEqual(sum(int(t["hit"]) for t in group), int(row["hits"]))
                    self.assertEqual(max(int(t["max_cnots"]) for t in group), int(row["max_cnots"]))
                    for field in ("cnots", "shots", "controlled_time", "ramp_time"):
                        self.assertAlmostEqual(np.mean([float(t[field]) for t in group]), float(row[field]))
                    self.assertAlmostEqual(np.mean([float(t["absolute_error"]) for t in group]),
                                           float(row["mae"]))

    def test_inclusive_tolerance_at_both_ends(self):
        energies = np.array([-2.0100001, -2.01, -2., -1.99, -1.9899999])
        expected = [False, True, True, True, False]
        assert_array_equal(bench.hit_mask(energies, -2.), expected)
        self.assertAlmostEqual(bench.median_hit_probability(energies, np.ones(5)/5, -2., repeats=1), .6)
        record = dict(energy=energies, shots=1, cnots=1, max_cnots=1, controlled_time=0., ramp_time=0.)
        data = {"edge": record}
        row, = rings.score(SPIN, data)
        self.assertEqual(row["hits"], 3)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"edges.csv"
            bench.write_trials(data, path, rings.MODELS[SPIN].H)
            with path.open(newline="") as f:
                self.assertEqual([int(t["hit"]) for t in csv.DictReader(f)], expected)

    def test_reject_invalid_budgets(self):
        with self.assertRaises(ValueError):
            rings.run("other", **SMALL)
        for key, bad in [("readout", 0), ("trials", 0), ("samples", 2), ("bits", 19),
                         ("repeats", 2), ("slices", 0), ("duration", np.inf),
                         ("probes", 0), ("substeps", 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                rings.run(SPIN, **dict(SMALL, **{key: bad}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
