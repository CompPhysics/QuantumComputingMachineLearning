"""Independent Hubbard HVA, grouped-measurement and optimizer checks.

Run python3 validate_hubbard_vqe.py with NumPy. The reference calculations
use the full 36-dimensional sector, including in the independent grid search.
"""
from itertools import combinations
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

if __package__:
    from . import hubbard_model as model, hubbard_vqe as vqe
else:
    import hubbard_model as model
    import hubbard_vqe as vqe


# Reconstruct the operators by directly applying c_i^dagger c_j to ordered
# lists of occupied spin orbitals, without boundary-sign shortcuts.
PAIRS = tuple(combinations(range(4), 2))
CONFIGS = [up + tuple(4+j for j in down) for up in PAIRS for down in PAIRS]
D = np.diag([4 * sum(i in occ and i+4 in occ for i in range(4)) for occ in CONFIGS])


def kinetic(start):
    matrix = np.zeros((36, 36))
    for spin in (0, 4):
        for site in (start, start+2):
            a, b = site + spin, (site+1) % 4 + spin
            for i, j in ((a, b), (b, a)):
                for col, occ in enumerate(CONFIGS):
                    if j in occ and i not in occ:
                        others = tuple(x for x in occ if x != j)
                        new = tuple(sorted(others + (i,)))
                        sign = (-1)**(occ.index(j) + new.index(i))
                        matrix[CONFIGS.index(new), col] -= sign
    return matrix


EVEN, ODD = kinetic(0), kinetic(1)
H = D + EVEN + ODD
D_SPECTRUM = np.linalg.eigh(D)
K_SPECTRUM = np.linalg.eigh(EVEN + ODD)


def dense(angles):
    """Full state evolution in physical angles via independent spectra."""
    t = np.atleast_2d(angles)
    psi = model.REF
    for j, (levels, vecs) in enumerate((D_SPECTRUM, K_SPECTRUM)*2):
        psi = ((psi @ vecs)*np.exp(-1j*t[:, j, None]*levels)) @ vecs.T
    return psi


class MeanCounts:
    """Deterministic probability-weighted counts, with a shot ledger."""
    def __init__(self):
        self.calls = []

    def multinomial(self, n, probabilities):
        self.calls.append((n, probabilities.copy()))
        return n * probabilities


class HubbardVQEChecks(unittest.TestCase):
    def test_uniform_invariant_subspace(self):
        S = vqe.SECTOR
        assert_allclose(S.T @ S, np.eye(3), atol=1e-14)
        assert_allclose(S @ (S.T @ model.REF), model.REF, atol=1e-14)
        assert_allclose(D @ S, S * [0, 4, 8], atol=1e-14)
        k = np.array([[0., -np.sqrt(12), 0.], [-np.sqrt(12), 0., -2.], [0., -2., 0.]])
        assert_allclose((EVEN+ODD) @ S, S @ k, atol=1e-14)
        # A single matching alone need not preserve the HVA subspace.
        self.assertGreater(np.linalg.norm((np.eye(36)-S@S.T) @ EVEN @ S), 1.)

    def test_amplitudes_and_period(self):
        angles = np.random.default_rng(8).normal(size=(7, 4))
        states = vqe.ansatz(angles)
        assert_allclose(states, dense(angles), atol=2e-14, rtol=0.)
        assert_allclose(vqe.ansatz(np.zeros(4))[0], model.REF, atol=1e-14)
        for shift in (np.pi/2)*np.eye(4):
            assert_allclose(vqe.ansatz(angles + shift), states, atol=1e-14)

    def test_readout_operators_and_joint_moments(self):
        for (rotation, scores), operator in zip(vqe.SETTINGS, (D, EVEN, ODD)):
            assert_allclose(rotation.T @ rotation, np.eye(36), atol=1e-14)
            assert_allclose(rotation.T @ np.diag(scores) @ rotation, operator, atol=1e-14)
            # Squaring the complete matching score includes cross correlations.
            second = rotation.T @ np.diag(scores**2) @ rotation
            assert_allclose(second, operator @ operator, atol=2e-14)
        self.assertEqual(vqe.MAX_READOUT_CNOT, 2 * 2 * 2)
        self.assertEqual(vqe.READOUT_CNOT, 2 * vqe.MAX_READOUT_CNOT)

    def test_readout_for_general_complex_states(self):
        rng = np.random.default_rng(92)
        states = rng.normal(size=(5, 36)) + 1j*rng.normal(size=(5, 36))
        states /= np.linalg.norm(states, axis=1)[:, None]
        sampler = MeanCounts()
        energy = vqe.measure(states, 37, sampler)
        assert_allclose(energy, np.einsum("bi,ij,bj->b", states.conj(), H, states), atol=2e-14)
        self.assertEqual([n for n, _ in sampler.calls], [37]*3)
        for (_, prob), (_, scores), op in zip(sampler.calls, vqe.SETTINGS, (D, EVEN, ODD)):
            # Compare full distributions of the scores, including degeneracies.
            levels, vecs = np.linalg.eigh(op)
            for e in np.unique(scores):
                projected = states @ vecs[:, np.isclose(levels, e)]
                assert_allclose(prob[:, scores == e].sum(axis=1),
                                (abs(projected)**2).sum(axis=1), atol=1e-14)

    def test_optimizer_against_direct_search(self):
        # Recompute a full sweep on each of 513 grid points, without Fourier fits.
        u = np.pi * np.array([1., 4., 3., 4.]) / 12
        shifts = np.linspace(-np.pi/2, np.pi/2, 513)
        for j in range(4):
            grid = u + shifts[:, None] * np.eye(4)[j]
            psi = dense(grid/4)
            energies = np.einsum("bi,ij,bj->b", psi.conj(), H, psi).real
            u = grid[np.argmin(energies)]
        sampler = MeanCounts()
        trained, cost = vqe.vqe(2, sampler, schedule=(37,))
        assert_allclose(trained, dense(np.tile(u/4, (2, 1))), atol=2e-14)
        self.assertEqual(cost, 3 * 4 * 5 * 37)
        self.assertEqual(len(sampler.calls), 3*4)
        self.assertEqual(sum(n * len(p) for n, p in sampler.calls), 2*cost)

    def test_sampled_training_and_cost(self):
        schedule = (23, 137)
        states, cost = vqe.vqe(4, np.random.default_rng(94), schedule)
        replay, _ = vqe.vqe(4, np.random.default_rng(94), schedule)
        assert_array_equal(states, replay)
        assert_allclose(np.linalg.norm(states, axis=1), 1., atol=1e-14)
        self.assertGreater(np.linalg.norm(states[0]-states[1]), 1e-8)
        self.assertEqual(cost, 3 * 4 * 5 * sum(schedule))
        self.assertEqual(vqe.CNOT_PER_ANSATZ, model.REF_CNOT + 2 * (4*2 + 8*2))
        self.assertEqual(60 * sum(vqe.TRAINING_SCHEDULE), 7_864_320)

    def test_invalid_inputs(self):
        rng = np.random.default_rng(8)
        for angles in ([1., 2., 3.], [0., np.nan, 0., 0.]):
            with self.assertRaises(ValueError):
                vqe.ansatz(angles)
        for bad in (0, -2, 1.5, True):
            with self.assertRaises(ValueError):
                vqe.measure(model.REF, bad, rng)
            with self.assertRaises(ValueError):
                vqe.vqe(bad, rng)
        for state in (np.ones(36), np.ones(1)):
            with self.assertRaises(ValueError):
                vqe.measure(state, 17, rng)


if __name__ == "__main__":
    unittest.main(verbosity=2)
