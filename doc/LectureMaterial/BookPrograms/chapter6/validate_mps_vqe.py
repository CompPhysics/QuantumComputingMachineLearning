"""Independent regression checks for the matched calculations in Section 6.7.4.

Run python3 BookPrograms/chapter6/validate_mps_vqe.py from doc/Book/BookFYS5419.
The tests compare the sector simulator with dense and gate-level calculations.
"""
from functools import lru_cache, reduce
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / name) for name in
                ("chapter6", "chapter5", "chapter3", "common")]
from dmrg_models import make_model, matrix
from mps_vqe import (CAPS, Correction, classical, diagnostics, fit, generators,
                     lipkin_bound, trial)
from pauli import PauliSum
from vqe_readout import Readout, self_test


# Load the Chapter 3 MPO independently of the circuit Hamiltonian. Labels in
# the following permutation are indices in the spin-major register.
@lru_cache(None)
def reference(name):
    H = matrix(make_model(name).mpo)
    signs = np.ones(len(H))
    site = np.arange(len(H))
    keep = []
    for j in range(len(H)):
        if name == "hubbard":
            up, down = format(j >> 4, "04b"), format(j % 16, "04b")
            site[j] = int("".join(a+b for a, b in zip(up, down)), 2)
            n = sum(up[i+1:].count("1") for i, b in enumerate(down) if b == "1")
            signs[j] = (-1)**n
            allowed = up.count("1") == down.count("1") == 2
        else:
            count = bin(j).count("1")
            allowed = count % 2 == 0 if name == "lipkin" else count == 2
        if allowed:
            keep.append(j)
    spin_H = signs[:, None]*H[np.ix_(site, site)]*signs[None, :]
    e, v = np.linalg.eigh(spin_H[np.ix_(keep, keep)])
    ground = np.zeros(len(H), complex)
    ground[keep] = v[:, 0]
    assert e[1]-e[0] > 1.e-6
    return spin_H, np.array(keep), e, ground, site, signs


def cut(psi, site, signs):
    """Entropy in bits after two complete sites from the reduced density matrix."""
    x = np.empty_like(psi)
    x[site] = signs*psi
    A = x.reshape(int(np.sqrt(len(x))), -1)
    w = np.linalg.eigvalsh(A @ A.conj().T)
    w = w[w > 1.e-12]
    return -w @ np.log2(w)


prepared = lru_cache(None)(trial)


def rotations(name, tr, angles):
    """Differentiate a product of dense sector unitaries by the chain rule.

    Compare with the shifted energies even when some individual generator
    eigenvalues are zero. The backward vector starts at H|psi>.
    """
    H, keep, *_ = reference(name)
    ops = [G.matrix()[np.ix_(keep, keep)] for G in generators(name)]
    v = tr.psi[keep]
    steps = []
    for j, theta in enumerate(angles):
        G = ops[j % len(ops)]
        w, Q = np.linalg.eigh(G)
        U = (Q * np.exp(-1j*theta*w)) @ Q.conj().T
        v = U @ v
        steps.append((U, -1j*G @ v))
    adjoint = H[np.ix_(keep, keep)] @ v
    derivative = np.empty(len(steps))
    for j in reversed(range(len(steps))):
        U, tangent = steps[j]
        derivative[j] = 2*np.vdot(adjoint, tangent).real
        adjoint = U.conj().T @ adjoint
    psi = np.zeros(len(H), complex)
    psi[keep] = v
    return psi, derivative


class States(unittest.TestCase):
    def test_exact_sector_and_site_cut(self):
        # Numbers from direct diagonalization of the Chapter 3 models.
        known = {"lipkin": (-4.21287670, .25588343), "pairing": (.63554847, .57779946),
                 "heisenberg": (-2., 1.20751875), "hubbard": (-2.10274848, 1.97996621)}
        self.assertEqual(set(known), set(CAPS))
        for name, (e0, entropy) in known.items():
            with self.subTest(model=name):
                H, _, E, psi, site, signs = reference(name)
                assert_allclose(prepared(name, None).H.matrix(), H, atol=1.e-12)
                self.assertAlmostEqual(E[0], e0)
                self.assertAlmostEqual(cut(psi, site, signs), entropy)
                row = diagnostics(name, psi)
                self.assertAlmostEqual(row["entropy"], entropy)
                self.assertEqual(row["rank"], {"lipkin": 3, "hubbard": 16}.get(name, 4))
                self.assertAlmostEqual(row["error"], 0.)
                self.assertAlmostEqual(row["overlap"], 1.)
                self.assertAlmostEqual(row["leakage"], 0.)

    def test_invalid_sector_and_angles(self):
        for name in CAPS:
            with self.subTest(model=name):
                tr = prepared(name, None)
                wrong = np.zeros_like(tr.psi)
                wrong[1] = 1.  # A single excitation is outside all four sectors.
                with self.assertRaises(ValueError):
                    diagnostics(name, wrong)
                ans = Correction(tr)
                for bad in (np.zeros(ans.n_params+1), np.full(ans.n_params, np.nan)):
                    with self.assertRaises(ValueError):
                        ans.gradient(bad)

    def test_same_state_at_zero_angles(self):
        for name, cap in CAPS.items():
            for chi in (None, cap):
                with self.subTest(model=name, chi=chi):
                    tr = prepared(name, chi)
                    ans = Correction(tr)
                    z = np.zeros(ans.n_params)
                    assert_allclose(ans.state(z), tr.psi, atol=1.e-11)
                    self.assertAlmostEqual(ans.energy(z), tr.energy)
                    if chi is None:
                        continue
                    row = classical(name, chi)
                    _, _, E, psi, site, signs = reference(name)
                    self.assertAlmostEqual(row["energy"], tr.energy)
                    self.assertAlmostEqual(row["error"], tr.energy-E[0])
                    self.assertAlmostEqual(row["overlap"], abs(np.vdot(psi, tr.psi))**2)
                    self.assertAlmostEqual(row["entropy"], cut(tr.psi, site, signs))
                    self.assertLessEqual(row["rank"], chi)
                    self.assertEqual(row["sweeps"], tr.sweeps)

    def test_charges_and_spectrum(self):
        for name in CAPS:
            _, keep, *_ = reference(name)
            for j, operator in enumerate(generators(name)):
                with self.subTest(model=name, j=j):
                    G = operator.matrix()
                    outside = np.setdiff1d(np.arange(len(G)), keep)
                    assert_allclose(G[np.ix_(outside, keep)], 0., atol=1.e-12)
                    assert_allclose(G, G.conj().T, atol=1.e-12)
                    assert_allclose(G.real, 0., atol=1.e-12)
                    # G^3 = G suffices for the four-term shift rule.
                    M = G[np.ix_(keep, keep)]
                    assert_allclose(M @ M @ M, M, atol=1.e-12)

    def test_shifted_vs_adjoint_gradient(self):
        rng = np.random.default_rng(774)
        for name, cap in CAPS.items():
            for chi in (None, cap):
                with self.subTest(model=name, chi=chi):
                    tr = prepared(name, chi)
                    ans = Correction(tr)
                    theta = rng.uniform(-.5, .5, ans.n_params)
                    psi, gradient = rotations(name, tr, theta)
                    assert_allclose(ans.state(theta), psi, atol=1.e-11)
                    assert_allclose(ans.gradient(theta), gradient, atol=1.e-10)
                    H = reference(name)[0]
                    self.assertAlmostEqual(ans.energy(theta), np.vdot(psi, H @ psi).real)
                    row = diagnostics(name, psi)
                    self.assertAlmostEqual(row["leakage"], 0.)
                    self.assertAlmostEqual(row["entropy"], cut(psi, *reference(name)[4:]))

    def test_reverse_order(self):
        tr = prepared("pairing", 2)
        ans = Correction(tr, reverse=True)
        x = np.linspace(.15, .53, ans.n_params)
        v = ans.circuit(x).run().psi.reshape(len(tr.psi), -1)
        self.assertAlmostEqual(abs(np.vdot(v[:, 0], ans.state(x))), 1.)
        self.assertLess(abs(np.vdot(ans.state(x), Correction(tr).state(x))), .999)

    def test_compiled_preparation_and_two_layers(self):
        for name, cap in CAPS.items():
            with self.subTest(model=name):
                tr = prepared(name, cap)
                ans = Correction(tr, layers=2)
                self.assertEqual(ans.n_params, 2*len(generators(name)))
                theta = np.linspace(.13, -.28, ans.n_params)
                circuit = ans.circuit(theta)
                self.assertEqual(circuit.n, tr.H.n+tr.work)
                v = circuit.run().psi.reshape(len(tr.psi), -1)
                assert_allclose(v[:, 1:], 0., atol=1.e-10)
                self.assertAlmostEqual(abs(np.vdot(v[:, 0], ans.state(theta))), 1.)
                # Each separately compiled string has one forward and one
                # reverse parity ladder. Charge all the preparation gates.
                ladders = sum(2*(len(s)-s.count("I")-1)
                              for G in generators(name) for s in G.terms)
                actual = sum(len(g.qubits) == 2 for g in circuit.gates)
                self.assertEqual(actual, tr.cnots + 2*ladders)


class Counted(Correction):
    """Log actual batch sizes independently of BFGS's counters."""

    def _energies(self, batch):
        self.sizes.append(len(batch))
        return super()._energies(batch)


class Optimization(unittest.TestCase):
    def test_history_and_energy_costs(self):
        for name, cap in CAPS.items():
            for chi in (None, cap):
                for layers in (1, 2):
                    with self.subTest(model=name, chi=chi, layers=layers):
                        ans = Counted(prepared(name, chi), layers=layers)
                        ans.sizes = []
                        result = fit(ans)
                        shifts = 4*ans.n_params
                        cumulative = np.cumsum(ans.sizes)
                        gradients = cumulative[np.array(ans.sizes) == shifts]
                        hist = result.history
                        self.assertEqual(result.gradient_calls, result.iterations+1)
                        self.assertEqual(result.gradient_calls, len(gradients))
                        self.assertEqual(result.evaluations, cumulative[-1])
                        self.assertEqual(hist[-1]["energies"], result.evaluations)
                        self.assertEqual(hist[0]["at_value"], 1)
                        self.assertAlmostEqual(hist[0]["energy"], ans.tr.energy)
                        for k, row in enumerate(hist):
                            self.assertEqual(row["iteration"], k)
                            self.assertEqual(row["energies"], gradients[k])
                            self.assertEqual(row["at_value"], gradients[k]-shifts)
                            if k:
                                self.assertGreater(row["at_value"], gradients[k-1])
                                self.assertLessEqual(row["energy"], hist[k-1]["energy"]+1.e-11)
                        self.assertLess(hist[-1]["energy"], hist[0]["energy"])
                        assert_allclose(result.psi, ans.state(result.theta), atol=1.e-11)
                        H, _, e, *_ = reference(name)
                        energy = np.vdot(result.psi, H @ result.psi).real
                        self.assertAlmostEqual(hist[-1]["energy"], energy)
                        self.assertGreaterEqual(energy, e[0]-1.e-11)
                        if result.stop == "gradient":
                            self.assertLess(hist[-1]["grad_norm"], 1.e-7)
                        elif result.stop == "limit":
                            self.assertEqual(result.iterations, 60)
                        else:
                            self.assertEqual(result.stop, "small_step")

    def test_exact_classical_and_stationary_initial_point(self):
        for name, chi in dict(lipkin=3, pairing=4, heisenberg=4, hubbard=16).items():
            with self.subTest(model=name):
                self.assertAlmostEqual(classical(name, chi)["energy"], reference(name)[2][0])
        ans = Correction(prepared("pairing", 4))
        result = fit(ans)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.evaluations, 1 + 4*ans.n_params)
        self.assertEqual(result.stop, "gradient")

    def test_lipkin_invariant_and_energy_floor(self):
        # R X R = Y, R Y R = X. Hence A commutes with the entire circuit
        # after preparation, at arbitrary depth. For any real t and fixed a,
        # <H> >= min eig(H + t A) - t a when a = <A>.
        R = np.array([[0, 1-1j], [1+1j, 0]]) / np.sqrt(2)
        A = reduce(np.kron, [R]*4)
        for g in generators("lipkin"):
            assert_allclose(A @ g.matrix(), g.matrix() @ A, atol=1.e-13)
        H, keep, energies, exact, *_ = reference("lipkin")
        for chi, t in [(None, .0621723952), (2, -.1092986944)]:
            tr = prepared("lipkin", chi)
            a = np.vdot(tr.psi, A @ tr.psi).real
            self.assertNotAlmostEqual(a, np.vdot(exact, A @ exact).real)
            lower = np.linalg.eigvalsh((H+t*A)[np.ix_(keep, keep)])[0]-t*a
            result = fit(Correction(tr))
            self.assertAlmostEqual(a, np.vdot(result.psi, A @ result.psi).real)
            self.assertAlmostEqual(result.history[-1]["energy"], lower, places=9)
            bound = lipkin_bound(tr)
            self.assertAlmostEqual(bound["invariant"], a, places=11)
            self.assertAlmostEqual(bound["multiplier"], t, places=7)
            self.assertAlmostEqual(bound["error"], lower-energies[0], places=10)

    def test_extended_lipkin(self):
        H, _, energies, _, *_ = reference("lipkin")
        # On each bit string, A flips every bit and attaches a phase
        # exp(i*pi*(4 - 2*weight)/4). The extra Z reverses that symmetry.
        A = np.fliplr(np.eye(16)) * [-(-1j)**bin(j).count("1") for j in range(16)]
        for chi, cnots in [(None, 32), (2, 60)]:
            with self.subTest(chi=chi):
                tr = prepared("lipkin", chi)
                ans = Correction(tr, extended=True)
                self.assertEqual(ans.n_params, 7)
                extra = ans.generators[-1].matrix()
                assert_allclose(A @ extra, -extra @ A, atol=1.e-12)
                result = fit(ans)
                psi = result.psi
                self.assertNotAlmostEqual(np.vdot(psi, A @ psi).real,
                                          np.vdot(tr.psi, A @ tr.psi).real)
                self.assertLess(abs(np.vdot(psi, H @ psi).real-energies[0]), 1.e-10)
                circuit = ans.circuit(result.theta)
                output = circuit.run().psi.reshape(16, -1)
                assert_allclose(output[:, 1:], 0., atol=1.e-10)
                self.assertAlmostEqual(abs(np.vdot(output[:, 0], psi)), 1.)
                # Six two-wire pairs of strings and one three-wire pair.
                self.assertEqual(cnots, tr.cnots + 6*4 + 8)
                self.assertEqual(sum(len(g.qubits) == 2 for g in circuit.gates), cnots)


class Measurements(unittest.TestCase):
    def test_spsa_accounting(self):
        from unittest.mock import patch
        from mps_vqe_examples import sampled_fit
        for name, cap in CAPS.items():
            for chi in (None, cap):
                ans = Correction(prepared(name, chi))
                groups = len(Readout(ans.tr.H).groups)
                # A constant measured energy must produce zero updates.
                # A distinct final measurement tests independence of reporting.
                draws = [np.array([3.])] * 6 + [np.array([2.])]
                with patch.object(Readout, "sample", side_effect=draws) as meter:
                    row = sampled_fit(ans, 19, steps=3, shots=50)
                self.assertEqual(meter.call_count, 7)
                self.assertTrue(all(c.args[1] == 50 for c in meter.call_args_list))
                self.assertEqual(row["preparations"], 7*groups*50)
                self.assertEqual(row["estimate"], 2.)
                self.assertAlmostEqual(row["energy"], ans.tr.energy)
                self.assertEqual(sampled_fit(ans, 2, steps=3), sampled_fit(ans, 2, steps=3))

    def test_readout(self):
        self_test()

    def test_group_variances_and_cost(self):
        sigma = .013
        for name, chi in CAPS.items():
            with self.subTest(model=name):
                tr = prepared(name, chi)
                read = Readout(tr.H)
                self.assertEqual(len(read.groups), 5 if name == "hubbard" else 3)
                variances = []
                energy = read.constant
                for group in read.groups:
                    op = PauliSum({w: tr.H.terms[w] for w in group})
                    acted = op.apply(tr.psi)
                    mean = np.vdot(tr.psi, acted).real
                    energy += mean
                    variances.append(np.linalg.norm(acted - mean*tr.psi)**2)
                self.assertAlmostEqual(energy, tr.energy)
                assert_allclose(variances, read.variances(tr.psi), atol=1.e-12)
                shots = int(np.ceil(sum(variances) / sigma**2))
                self.assertEqual(read.budget(tr.psi, sigma), shots*len(variances))


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (States, Optimization, Measurements))
    if not unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("VQE/DMRG validation failed")
