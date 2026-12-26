"""Section 7.7.8. Independent checks of preparation, paths and filtering.

Run python3 BookPrograms/chapter7/validate_mps_rodeo.py from doc/Book/BookFYS5419.
The validation uses the full physical register for the projected circuit
and enumerates short signed-time histories without a density matrix.
"""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

programs = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(programs/d) for d in ("chapter7", "chapter5", "chapter3", "common")]
from dmrg_models import make_model, matrix
from mps_filter import Filter, self_test as filter_test
from mps_paths import (CAPS, MODELS, Paths, direct, expand, growth_step, indices,
                       restrict, specialized_seed)
from mps_projector import projected_circuit, self_test as projector_test
from mps_rodeo import (GRID, TARGET, TICK, even_hubbard, filter_for, first_hit,
                       history, hubbard_dimer_costs)
from statevector import StateVector

paths = lru_cache(None)(Paths)


def evolution(H, time):
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j*time*w)) @ V.conj().T


class Preparation(unittest.TestCase):
    def test_product_and_direct_mps(self):
        # Chapter 6 preparation counts and energies before any variational layer.
        known = dict(lipkin=(0, 28, -4.21128262), pairing=(12, 28, .64945325),
                     heisenberg=(5, 28, -1.65138782), hubbard=(165, 1144, -1.77191588))
        for name, (label, gates, energy) in known.items():
            with self.subTest(name=name):
                ref = direct(name)
                v = expand(name, ref.psi)
                self.assertAlmostEqual(abs(v[label]), 1.)
                self.assertEqual((ref.cnot, ref.sweeps), (0, 0))
                H = MODELS[name].H
                seed = direct(name, CAPS[name])
                self.assertEqual(seed.cnot, gates)
                self.assertAlmostEqual(np.vdot(seed.psi, H @ seed.psi).real, energy)
                large = direct(name, 2*CAPS[name])
                self.assertAlmostEqual(np.vdot(large.psi, H @ large.psi).real,
                                       np.linalg.eigvalsh(H)[0], places=10)

    def test_vqe_costs(self):
        for name, model in MODELS.items():
            for cap in (None, CAPS[name]):
                with self.subTest(name=name, cap=cap):
                    raw, trained = direct(name, cap), direct(name, cap, vqe=True)
                    self.assertEqual(trained.cnot - raw.cnot, 128 if name == "hubbard" else 24)
                    self.assertGreater(trained.training, 0)
                    def energy(psi):
                        return np.vdot(psi, model.H @ psi).real
                    self.assertLessEqual(energy(trained.psi), energy(raw.psi) + 1.e-10)

    def test_signed_hubbard_order(self):
        # Exchange each down creation operator past occupied up modes to
        # its right. A bare permutation of the bits gives the wrong hopping.
        site, signs = [], []
        for index in indices("hubbard"):
            bits = format(index, "08b")
            up, down = bits[:4], bits[4:]
            site.append(int("".join(a+b for a, b in zip(up, down)), 2))
            swaps = sum(up[j+1:].count("1") for j in range(4) if down[j] == "1")
            signs.append((-1)**swaps)
        H = matrix(make_model("hubbard").mpo)[np.ix_(site, site)]
        assert_allclose(H * np.outer(signs, signs), MODELS["hubbard"].H, atol=1.e-13)
        P = paths("hubbard").ref.P
        dimer = np.linalg.eigh(paths("hubbard").ref.H_low)[1][:, 0]
        local = np.zeros(16)
        local[[12, 9, 6, 3]] = dimer
        columns = np.kron(np.eye(16)[:, [12, 9, 6, 3]], local[:, None])[site]
        # Allow a common sign for the appended dimer, never per-column signs.
        overlap = P.T @ (columns * np.array(signs)[:, None])
        assert_allclose(overlap, np.sign(overlap[0, 0])*np.eye(4), atol=1.e-12)

    def test_coarse_seeds(self):
        for name, cnots in dict(lipkin=12, pairing=20, heisenberg=24, hubbard=344).items():
            with self.subTest(name=name):
                x = paths(name)
                psi = x.seed.psi
                self.assertEqual(x.seed.cnot, cnots)
                self.assertAlmostEqual(abs(np.vdot(x.ref.phi0, psi)), 1.)
                self.assertAlmostEqual(abs(np.vdot(np.linalg.eigh(x.start)[1][:, 0], psi)), 1.)
                if name == "pairing":
                    # Three active levels and two pairs, with the fourth empty.
                    H = np.diag([1.5, 3.5, 5.5]) - .5*np.ones((3, 3))
                    assert_allclose(x.ref.H_low, H)
                    ground = np.linalg.eigh(H)[1][:, 0]
                    self.assertAlmostEqual(abs(np.vdot(ground, psi[[0, 1, 3]])), 1.)
                else:
                    control = specialized_seed(name)
                    self.assertAlmostEqual(abs(np.vdot(control.psi, psi)), 1.)
                    self.assertLess(control.cnot, cnots)

    def test_change_only_the_cap(self):
        for name in MODELS:
            x, small = paths(name), paths(name, 1)
            assert_allclose(x.start, small.start)
            assert_allclose(x.ref.A, small.ref.A)
            assert_allclose(x.ref.P, small.ref.P)
            self.assertLess(x.residual, 1.e-11)
            self.assertGreater(small.residual, .1)
            self.assertLess(small.ref.initial_ground_weight, .999)
            # Unitary evolution on either fixed path preserves their overlap.
            for route in ("refine", "grow"):
                a, b = [obj.evolve(route, T=1., slices=8).psi for obj in (x, small)]
                self.assertAlmostEqual(abs(np.vdot(a, b))**2, small.ref.initial_ground_weight)


class Evolution(unittest.TestCase):
    def test_projector_synthesis(self):
        projector_test()

    def test_physical_projected_action(self):
        rng = np.random.default_rng(883)
        for name in MODELS:
            with self.subTest(name=name):
                x, t = paths(name), .49
                dim = 2**x.n
                circ = projected_circuit(expand(name, x.columns), x.values, t)
                self.assertEqual(circ.n, x.n)
                self.assertEqual(x.A_cost, 3*len(x.values)*(dim-2))
                self.assertEqual(sum(bool(g.controls) for g in circ.gates), x.A_cost)
                # Test both the projected space and its orthogonal complement.
                v = rng.normal(size=dim) + 1j*rng.normal(size=dim)
                v /= np.linalg.norm(v)
                expected = v.copy()
                i = indices(name)
                expected[i] = evolution(x.ref.A, t) @ v[i]
                assert_allclose(x.projected(v[i], t), expected[i], atol=1.e-12)
                actual = circ.run(StateVector(x.n, v)).psi
                phase = np.exp(1j*t*x.values.sum()/dim)
                assert_allclose(actual, phase*expected, atol=1.e-11, rtol=0)

    def test_growth_generator(self):
        h = 1.e-6
        for name, model in MODELS.items():
            x = paths(name)
            assert_allclose(growth_step(name, .13, 1.), model.step(.13), atol=1.e-13)
            for s in (0., .37, 1.):
                right, left = (growth_step(name, dt, s) for dt in (h, -h))
                H = 1j*(right-left)/(2*h)
                assert_allclose(H, (1-s)*x.start + s*model.H, atol=1.e-9, rtol=0)
                U = growth_step(name, .21, s)
                assert_allclose(U.conj().T @ U, np.eye(len(U)), atol=1.e-12)

    def test_paths_and_costs(self):
        for name, model in MODELS.items():
            for route in ("grow", "refine"):
                with self.subTest(name=name, route=route):
                    x = paths(name)
                    zero = x.evolve(route, T=0.)
                    assert_allclose(zero.psi, x.seed.psi)
                    self.assertEqual(zero.cnot, x.seed.cnot)
                    errors = []
                    for L in (12, 24):
                        out = x.evolve(route, T=2., slices=L)
                        exact = x.evolve(route, T=2., slices=L, exact=True)
                        self.assertIsNone(exact.cnot)
                        cost = x.seed.cnot + L*model.RAMP_CNOT
                        if route == "refine":
                            cost += (L+1)*x.A_cost
                            self.assertAlmostEqual(abs(np.vdot(exact.psi, x.ref.evolve(2., L))), 1.)
                        self.assertEqual(out.cnot, cost)
                        errors.append(1-abs(np.vdot(out.psi, exact.psi))**2)
                    self.assertLess(errors[1], errors[0]/10)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            restrict("pairing", np.eye(16)[0])
        for args in [("bad", 1., 3), ("grow", -1., 2), ("refine", 1., 0)]:
            with self.assertRaises(ValueError):
                paths("lipkin").evolve(*args)


class Filtering(unittest.TestCase):
    def test_hubbard_dimer_saving_includes_restarts(self):
        result = hubbard_dimer_costs()
        self.assertAlmostEqual(result["overlap"], 1.)
        self.assertEqual(result["cycles"], 8)
        self.assertGreaterEqual(result["fidelity"], TARGET)
        self.assertEqual(result["per_attempt"], 344-6)
        self.assertAlmostEqual(result["saving"], 338/result["acceptance"], places=7)

    def test_hubbard_flip_and_weights(self):
        # Swapping the two blocks of two occupied modes has fermionic sign +1.
        flip = np.eye(36).reshape(6, 6, 36).transpose(1, 0, 2).reshape(36, 36)
        ref = direct("hubbard").psi
        even = even_hubbard()
        self.assertEqual(even.cnot, 7)
        assert_allclose(even.psi, (ref + flip @ ref)/np.sqrt(2), atol=1.e-13)
        assert_allclose(flip @ even.psi, even.psi)
        model = MODELS["hubbard"]
        for op in (model.H, model.step(TICK/2)):
            assert_allclose(flip @ op, op @ flip, atol=1.e-13)
        E, V = np.linalg.eigh(model.H)
        # The ground state is even. The lowest excited eigenspace is odd.
        for level, parity in [(E[0], 1), (E[1], -1)]:
            space = V[:, abs(E-level) < 1.e-10]
            assert_allclose(flip @ space, parity*space, atol=1.e-12)
            p = np.linalg.norm(space.conj().T @ ref)**2
            self.assertGreater(p, .2)
            self.assertAlmostEqual(np.linalg.norm(space.conj().T @ even.psi)**2,
                                   (1+parity)*p)

    def test_hubbard_filter_resolution(self):
        model = MODELS["hubbard"]
        x = direct("hubbard", CAPS["hubbard"])
        for r in (1, 2):
            f = filter_for("hubbard", r)
            self.assertEqual(f.dt, TICK)
            self.assertEqual(f.step_cost, r*model.CONTROLLED_CNOT)
            assert_allclose(f.U, np.linalg.matrix_power(model.step(TICK/r), r), atol=1.e-13)
            rows = history(x, r)
            hit = first_hit(rows)
            if r == 1:
                self.assertIsNone(hit)
                self.assertLess(max(row["fidelity"] for row in rows), TARGET)
            else:
                self.assertEqual(hit["cycles"], 10)
                self.assertGreaterEqual(hit["fidelity"], TARGET)
                mean_ticks = hit["calls"]*(GRID+1)/2
                self.assertAlmostEqual(hit["time"], TICK*mean_ticks)
                self.assertAlmostEqual(hit["cnot"], x.cnot/hit["acceptance"]
                                       + 2*model.CONTROLLED_CNOT*mean_ticks)

    def test_two_levels(self):
        filter_test()

    def test_exact_grid(self):
        for name, model in MODELS.items():
            x = direct(name, CAPS[name])
            E, V = np.linalg.eigh(model.H)
            dt, K = .125, 19
            target = E[0] + .11
            f = np.mean(np.cos(np.outer(E-target, dt*np.arange(1, K+1))/2)**2, axis=1)
            weights = abs(V.conj().T @ x.psi)**2
            rows = Filter(model.H, dt=dt).history(x.psi, target, 5, K, x.cnot)
            for m, row in enumerate(rows):
                w = weights * f**m
                assert_allclose([row["acceptance"], row["fidelity"], row["error"]],
                                [w.sum(), w[0]/w.sum(), w @ (E-E[0])/w.sum()], atol=1.e-11)
                if m:
                    self.assertTrue(np.isnan(row["cnot"]))

    def test_digital_enumeration_and_restarts(self):
        # Enumerate all signed time pairs and stop branches on rejection.
        # Each state's squared norm includes the probability of that branch.
        for name, model in MODELS.items():
            x = paths(name).evolve("grow", T=.8, slices=5)
            dt, K = .175, 2
            E, V = np.linalg.eigh(model.H)
            target = E[0]-.12
            U = model.step(dt)
            times = (-2, -1, 1, 2)
            P, good, error, cycles, steps, failed = np.zeros(6)
            for k, l in product(times, repeat=2):
                y = np.exp(1j*target*dt*k)*np.linalg.matrix_power(U, k) @ x.psi
                passed = (x.psi+y)/2
                cycles += 1 + np.linalg.norm(passed)**2
                steps += abs(k) + abs(l)*np.linalg.norm(passed)**2
                z = np.exp(1j*target*dt*l)*np.linalg.matrix_power(U, l) @ passed
                out = (passed+z)/2
                failed += np.linalg.norm((x.psi-y)/2)**2 + np.linalg.norm((passed-z)/2)**2
                norm = np.linalg.norm(out)**2
                P += norm
                good += abs(np.vdot(V[:, 0], out))**2
                error += np.vdot(out, model.H @ out).real - E[0]*norm
            N = len(times)**2
            self.assertAlmostEqual(P + failed, N)
            filt = Filter(model.H, model.step, model.CONTROLLED_CNOT, dt)
            row = filt.history(x.psi, target, 2, K, x.cnot)[2]
            cost = x.cnot*N + model.CONTROLLED_CNOT*steps
            assert_allclose([row[k] for k in ("acceptance", "fidelity", "error", "attempts",
                                               "calls", "steps", "time", "cnot")],
                            [P/N, good/P, error/P, N/P, cycles/P, steps/P, dt*steps/P, cost/P],
                            atol=1.e-11, rtol=1.e-11)


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (Preparation, Evolution, Filtering))
    if not unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("DMRG, paths and filtering validation failed")
