"""Check the four-spin laboratory with independent full-register calculations.

Run python3 validate_heisenberg_comparison.py. Only NumPy and the companion
heisenberg_model.py are required. Diagonalization belongs to these checks.
"""
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import heisenberg_model as ring


def site(a, j):
    return np.kron(np.kron(np.eye(2**j), a), np.eye(2**(3-j)))


X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
BONDS = [sum(site(a, j) @ site(a, (j+1) % 4) for a in (X, Y, Z)) / 4
         for j in range(4)]
A, B = BONDS[0] + BONDS[2], BONDS[1] + BONDS[3]
H = A + B
F = -sum((-1)**j * site(Z, j) for j in range(4)) / 2
S2 = sum(np.linalg.matrix_power(sum(site(a, j) for j in range(4)) / 2, 2)
         for a in (X, Y, Z))
INDEX = [sum(8 >> j for j in down) for down in ring.BASIS]
EMBED = np.eye(16)[:, INDEX]
SINGLET = np.array([0, 1, -1, 0]) / np.sqrt(2)
REF = np.kron(SINGLET, SINGLET)
NEEL = np.eye(16)[0b0101]


def unitary(matrix, t):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.exp(-1j * t * values)) @ vectors.conj().T


def full_step(dt, even, odd, field):
    """One full-register midpoint step, including scalar phases."""
    left = unitary(F, field * dt/2) @ unitary(A, even * dt/2)
    return left @ unitary(B, odd * dt) @ left.T  # A, B and F are real symmetric


class Histograms:
    """Record the actual sampling laws, and remove sampling noise in checks."""

    def __init__(self):
        self.calls = []

    def multinomial(self, shots, probabilities):
        self.calls.append((shots, probabilities.copy()))
        return shots * probabilities


class FourSpins(unittest.TestCase):
    def test_magnetization_sector(self):
        self.assertEqual(sorted(INDEX), [3, 5, 6, 9, 10, 12])
        for full, reduced in [(A, ring.EVEN), (B, ring.ODD), (H, ring.H)]:
            assert_allclose(full @ EMBED, EMBED @ reduced)
        assert_allclose(np.linalg.eigvalsh(ring.H), [-2, -1, 0, 0, 0, 1], atol=1e-14)

    def test_references_and_marshall_sign(self):
        assert_allclose(EMBED @ ring.REF, REF)
        assert_allclose(EMBED @ ring.NEEL, NEEL)
        assert_allclose(F @ NEEL, -2*NEEL)
        assert_allclose(A @ REF, -1.5*REF)
        ground = np.linalg.eigh(H)[1][:, 0]
        plus = abs(REF)
        self.assertAlmostEqual(abs(np.vdot(ground, REF))**2, .75)
        self.assertAlmostEqual(abs(np.vdot(ground, plus))**2, 1/12)

    def test_controlled_phase_and_reversal(self):
        for dt in (.07, -.36, 1.9):
            u = ring.step(dt)
            assert_allclose(EMBED @ u, full_step(dt, 1, 1, 0) @ EMBED, atol=1e-13)
            assert_allclose(ring.step(-dt) @ u, np.eye(6), atol=1e-13)

    def test_local_splitting_order(self):
        def error(t):
            return np.linalg.norm(EMBED @ ring.step(t) - unitary(H, t) @ EMBED)
        self.assertAlmostEqual(error(.08) / error(.04), 8., delta=.04)

    def test_two_paths_by_full_register_evolution(self):
        steps, duration = 11, 2.7
        up, grow = NEEL, REF
        for j in range(steps):
            s = (1 - np.cos(np.pi*(j+.5)/steps)) / 2
            up = full_step(duration/steps, s, s, 1-s) @ up
            grow = full_step(duration/steps, 1, s, 0) @ grow
        assert_allclose(EMBED @ ring.growth(duration, steps), grow, atol=1e-13)
        assert_allclose(EMBED @ ring.ramp(duration, steps), up, atol=1e-13)
        assert_allclose(S2 @ grow, 0., atol=1e-13)
        self.assertGreater(np.linalg.norm(S2 @ up), .1)

    def test_hva_order_and_reachability(self):
        angles = np.array([[0., 0.], [-1., .2], [.33, .81]])
        actual = ring.ansatz(angles) @ EMBED.T
        expected = [unitary(A, b) @ unitary(B, a) @ REF for a, b in angles]
        assert_allclose(actual, expected, atol=1e-13)
        assert_allclose(actual @ S2.T, 0., atol=1e-13)
        # Analytic test angles are never passed to the finite-shot optimizer.
        a = .5*np.arccos(1/3)
        solution = EMBED @ ring.ansatz((a, np.pi/2-a))[0]
        assert_allclose(H @ solution, -2*solution, atol=1e-13)

    def test_one_harmonic_in_twice_each_angle(self):
        for coordinate in range(2):
            angles = np.tile([.23, .76], (16, 1))
            angles[:, coordinate] += np.arange(16) * np.pi / 16
            psi = ring.ansatz(angles) @ EMBED.T
            energy = np.sum(psi.conj() * (psi @ H.T), axis=1)
            assert_allclose(np.fft.fft(energy)[2:-1], 0., atol=1e-13)

    def test_grouped_readout_for_complex_states(self):
        rng = np.random.default_rng(33)
        psi = rng.normal(size=(9, 6)) + 1j * rng.normal(size=(9, 6))
        psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        full = psi @ EMBED.T
        recorder = Histograms()
        energy = ring.measure(psi, 117, recorder)
        expected = np.sum(full.conj() * (full @ H.T), axis=1)
        assert_allclose(energy, expected, atol=1e-13)
        self.assertEqual(len(recorder.calls), 3)
        self.assertEqual([n for n, _ in recorder.calls], [117]*3)
        assert_allclose(recorder.calls[0][1], abs(full[:, INDEX])**2, atol=1e-14)
        for (_, prob), pauli in zip(recorder.calls[1:], (X, Y)):
            # Project independently onto each four-bit string of eigenvalues.
            one = np.linalg.eigh(pauli)[1][:, ::-1]
            basis = np.kron(np.kron(one, one), np.kron(one, one))
            assert_allclose(prob, abs(full @ basis.conj())**2, atol=1e-14)

    def test_training_and_replay(self):
        def run(seed):
            return ring.vqe(48, np.random.default_rng(seed), (128, 512, 2048))
        x, cost = run(781)
        self.assertEqual(cost, 2*3*3*(128 + 512 + 2048))
        assert_array_equal(x, run(781)[0])
        self.assertFalse(np.allclose(x, run(782)[0]))
        assert_allclose(np.linalg.norm(x, axis=1), 1.)
        # Loose physical check independent of a particular hit count.
        self.assertLess(np.sum(x.conj() * (x @ ring.H), axis=1).real.mean(), -1.97)

    def test_gate_accounting(self):
        self.assertEqual(ring.REF_CNOT, 2)
        self.assertEqual(ring.SEED_CNOT, 2)
        self.assertEqual(ring.RAMP_CNOT, 6*3)
        self.assertEqual(ring.CONTROLLED_CNOT, 6*3*4)
        self.assertEqual(ring.CNOT_PER_ANSATZ, 2 + 4*3)

    def test_invalid_inputs(self):
        for build in (ring.ramp, ring.growth):
            for args in [(np.nan, 2), (-1, 2), (1, 0), (1, 1.5)]:
                with self.assertRaises(ValueError):
                    build(*args)
        for angles in [[1], [0, np.inf]]:
            with self.assertRaises(ValueError):
                ring.ansatz(angles)
        for state, shots in [(np.ones(6), 40), (REF, 40), (ring.REF, 0)]:
            with self.assertRaises(ValueError):
                ring.measure(state, shots, Histograms())


if __name__ == "__main__":
    unittest.main(verbosity=2)
