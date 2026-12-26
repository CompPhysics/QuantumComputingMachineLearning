"""Section 3.9. Independent small-system checks for DMRG and preparation.

Run python3 validate_dmrg.py. NumPy, Matplotlib and the book's chapter3 and common
modules are needed. Dense calculations below provide reference answers. None
of these reference vectors are passed to the variational solver.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "common")]
from dmrg import expectation, solve
from dmrg_models import exact, make_model, matrix, lipkin_even_basis
from models import HeisenbergModel, HubbardModel, LipkinModel, PairingModel
from mps_tools import (from_vector, right_canonical, schmidt_weights,
                       sequential, to_vector, unitaries)


# Default four-site energies and sufficient bond dimensions for exact recovery.
CASES = {"lipkin": (-4.212876697278, 3), "pairing": (0.635548473576, 4),
         "heisenberg": (-2., 4), "hubbard": (-2.102748483462, 16)}


def check_rows(tensors):
    for a in tensors:
        rows = a.reshape(a.shape[0], -1)
        assert_allclose(rows @ rows.conj().T, np.eye(len(rows)), atol=2e-12, rtol=0)


class Operators(unittest.TestCase):
    """Check MPOs entry by entry using the earlier many-body implementations."""

    def test_lipkin_doublets(self):
        # Each binary word selects one fermion in each of the four doublets.
        model = make_model("lipkin", eps=1.3, V=-0.4, W=0.2)
        basis, H = LipkinModel(4, **model.couplings).sector_hamiltonian(4)
        keep = [basis.position[sum(basis.bit(2*i + s) for i, s in enumerate(word))]
                for word in product(range(2), repeat=4)]
        assert_allclose(matrix(model.mpo), H[np.ix_(keep, keep)], atol=1e-13)

    def test_pairing_all_pair_numbers(self):
        # Project fermionic determinants with zero or two particles per level.
        model = make_model("pairing", xi=0.8, g=1.7)
        fermions = PairingModel(4, **model.couplings)
        ref = np.zeros((16, 16))
        for n in range(5):
            basis, H = fermions.sector_hamiltonian(2*n)
            words = [w for w in product(range(2), repeat=4) if sum(w) == n]
            keep = [basis.position[sum(3 << (6-2*i) for i, b in enumerate(w) if b)]
                    for w in words]
            labels = [sum(b << (3-i) for i, b in enumerate(w)) for w in words]
            ref[np.ix_(labels, labels)] = H[np.ix_(keep, keep)]
        assert_allclose(matrix(model.mpo), ref, atol=1e-13)

    def test_heisenberg_pauli_sum(self):
        for L, periodic in ((2, True), (4, False), (4, True)):
            model = make_model("heisenberg", L, periodic=periodic, J=1.7)
            ref = HeisenbergModel(L, periodic=periodic, J=1.7).full_matrix()
            assert_allclose(matrix(model.mpo), ref, atol=1e-13)

    def test_hubbard_all_fermion_sectors(self):
        for periodic in (False, True):
            model = make_model("hubbard", periodic=periodic, t=0.8, U=3.6)
            fermions = HubbardModel(4, periodic=periodic, **model.couplings)
            ref = np.zeros((256, 256))
            for n in range(9):
                basis, H = fermions.sector_hamiltonian(n)
                ref[np.ix_(basis.states, basis.states)] = H
            assert_allclose(matrix(model.mpo), ref, atol=1e-13)

    def test_hubbard_boundary_parity(self):
        # Hop from site 0 to 3. One intervening fermion reverses the sign.
        H = matrix(make_model("hubbard").mpo)
        for spin in (0, 1):
            first, last = 1 << (7-spin), 1 << (1-spin)
            spectator = 1 << 4
            self.assertEqual(H[last, first], -1.)
            self.assertEqual(H[last + spectator, first + spectator], 1.)

    def test_sector_references(self):
        for name, (e0, _) in CASES.items():
            with self.subTest(name=name):
                model = make_model(name)
                e, x = exact(model)
                self.assertAlmostEqual(e, e0, places=10)
                self.assertAlmostEqual(np.linalg.norm(x), 1.)
                assert_allclose(matrix(model.mpo) @ x, e*x, atol=2e-12, rtol=0)


class Variational(unittest.TestCase):
    def test_lipkin_parity_and_quasispin(self):
        model = make_model("lipkin")
        D = lipkin_even_basis(model.L)
        self.assertEqual(D.shape, (16, 3))
        assert_allclose(D.T @ D, np.eye(3), atol=1e-14)
        even = np.array([sum(bits) % 2 == 0 for bits in product(range(2), repeat=4)])
        H = matrix(model.mpo)
        full = np.linalg.eigvalsh(H[np.ix_(even, even)])
        symmetric = np.linalg.eigvalsh(D.T @ H @ D)
        assert_allclose(full[:2], symmetric[:2], atol=1e-12)
        for chi, leakage in [(2, 8.62792468e-6), (3, 0.)]:
            x = to_vector(solve(model, chi).cores)
            self.assertLess(np.linalg.norm(x[~even]), 1e-12)
            self.assertAlmostEqual(1 - np.linalg.norm(D.T @ x)**2, leakage, places=11)

    def test_hubbard_stalled_sweep(self):
        model = make_model("hubbard")
        result = solve(model, 2)
        for i, q in enumerate(result.bonds):
            assert_array_equal(q.sum(axis=1), np.full(len(q), i))
        x = to_vector(result.cores)
        double = np.array([sites.count(3)/4 for sites in product(range(4), repeat=4)])
        self.assertAlmostEqual(double @ abs(x)**2, 0.)
        self.assertAlmostEqual(result.energy, 0.)
        self.assertAlmostEqual(np.linalg.norm(matrix(model.mpo) @ x - result.energy*x)**2, 8.)


    def test_ground_states_and_sequential_preparation(self):
        for name, (_, chi) in CASES.items():
            with self.subTest(name=name):
                model = make_model(name)
                result = solve(model, chi)
                e, x = exact(model)
                self.assertAlmostEqual(result.energy, e, places=10)
                y = to_vector(result.cores)
                self.assertAlmostEqual(abs(np.vdot(x, y))**2, 1., places=10)
                z, leak = sequential(result.cores)
                assert_allclose(z, y, atol=2e-12, rtol=0)
                self.assertLess(leak, 1e-22)

    def test_local_charge_flow_and_canonical_form(self):
        for name, (_, chi) in CASES.items():
            model = make_model(name)
            for cap in (2, chi):
                with self.subTest(name=name, cap=cap):
                    result = solve(model, cap)
                    check_rows(result.cores)   # final center is the leftmost site
                    q = result.bonds
                    assert_array_equal(q[0][0], np.zeros_like(model.target))
                    assert_array_equal(q[-1][0], model.target)
                    for i, a in enumerate(result.cores):
                        self.assertEqual(a.shape, (len(q[i]), model.d, len(q[i+1])))
                        self.assertLessEqual(a.shape[2], cap)
                        left, site, right = np.where(np.abs(a) > 1e-12)
                        diff = q[i][left] + model.charges[site] - q[i+1][right]
                        for k, modulus in enumerate(model.mod):
                            if modulus:
                                diff[:, k] %= modulus
                        assert_array_equal(diff, np.zeros_like(diff))

    def test_complex_rayleigh_quotient(self):
        model = make_model("hubbard")
        rng = np.random.default_rng(37)
        cores = [rng.normal(size=(l, 4, r)) + 1j*rng.normal(size=(l, 4, r))
                 for l, r in [(1, 3), (3, 2), (2, 4), (4, 1)]]
        x = to_vector(cores)
        exact_mean = np.vdot(x, matrix(model.mpo) @ x) / np.vdot(x, x)
        self.assertAlmostEqual(expectation(cores, model.mpo), exact_mean.real, places=11)

    def test_variational_bound_and_overlap(self):
        for name in CASES:
            with self.subTest(name=name):
                model = make_model(name)
                result = solve(model, 2)
                e, x = exact(model)
                y = to_vector(result.cores)
                self.assertAlmostEqual(np.linalg.norm(y), 1.)
                self.assertGreaterEqual(min(result.energies), e - 1e-11)
                self.assertAlmostEqual(result.energy, np.vdot(y, matrix(model.mpo) @ y).real)
                # A state of bond dimension two has rank at most two at the center.
                bound = np.linalg.svd(x.reshape(model.d**2, -1), compute_uv=False)
                self.assertLessEqual(abs(np.vdot(x, y))**2, sum(bound[:2]**2) + 1e-11)

    def test_pairing_norm_and_energy_optima_differ(self):
        model = make_model("pairing")
        _, x = exact(model)
        # The only cut that needs truncation here is 2|2.
        u, s, vh = np.linalg.svd(x.reshape(4, 4))
        y = ((u[:, :2] * s[:2]) @ vh[:2]).ravel()
        y /= np.linalg.norm(y)
        e_svd = np.vdot(y, matrix(model.mpo) @ y).real
        result = solve(model, 2)
        self.assertAlmostEqual(e_svd, 0.649894292026, places=10)
        self.assertAlmostEqual(result.energy, 0.649453250989, places=10)
        self.assertLess(result.energy, e_svd)
        self.assertLess(abs(np.vdot(x, to_vector(result.cores))), abs(np.vdot(x, y)))

    def test_open_chain_two_sweeps(self):
        model = make_model("heisenberg", L=12, periodic=False)
        result = solve(model, 4, sweeps=2, tol=0.)
        self.assertEqual(len(result.energies), 2)
        self.assertEqual(len(result.discarded), 2)
        self.assertFalse(result.converged)
        self.assertTrue(all(0 <= w <= 1 for w in result.discarded))
        self.assertGreater(result.energy, -5.142090633)
        self.assertLess(result.energy, -5.12)
        check_rows(result.cores)

    def test_forbidden_product_states(self):
        for name, wrong in (("pairing", [0]*4), ("lipkin", [0, 0, 0, 1]),
                            ("hubbard", [2]*4), ("heisenberg", [1]*4)):
            with self.assertRaises(ValueError):
                solve(make_model(name), 2, start=wrong)

    def test_invalid_solver_arguments(self):
        model = make_model("lipkin")
        for options in (dict(chi=0), dict(chi=2, sweeps=-1), dict(chi=2, tol=-1),
                        dict(chi=2, start=[0]*3), dict(chi=2, start=[0, 0, 0, 2])):
            with self.assertRaises(ValueError):
                solve(model, **options)


class Compression(unittest.TestCase):
    def test_middle_cut_probabilities(self):
        losses = {"lipkin": 0.000194712393, "pairing": 0.001742638483,
                  "heisenberg": 1/6, "hubbard": 0.2628126042}
        for name, loss in losses.items():
            model = make_model(name)
            _, psi = exact(model)
            w = schmidt_weights(psi, model.d, 2)
            self.assertAlmostEqual(sum(w), 1.)
            self.assertAlmostEqual(sum(w[2:]), loss, places=9)
            if name == "heisenberg":
                assert_allclose(w, [3/4, 1/12, 1/12, 1/12], atol=1e-12)

    def test_twelve_spins(self):
        e, x = exact(make_model("heisenberg", L=12, periodic=False))
        self.assertAlmostEqual(e, -5.142090632841, places=10)
        for cut, tail in ((6, 0.0002619749), (5, 0.0014532460), (7, 0.0014532460)):
            self.assertAlmostEqual(sum(schmidt_weights(x, 2, cut)[4:]), tail, places=9)
        cores, loss = from_vector(x, 2, 4)
        self.assertAlmostEqual(sum(loss), 0.004808982869, places=9)
        self.assertAlmostEqual(1-abs(np.vdot(x, to_vector(cores)))**2, sum(loss), places=12)

    def test_complex_state_and_orthogonal_residuals(self):
        rng = np.random.default_rng(647)
        x = rng.normal(size=64) + 1j*rng.normal(size=64)
        x /= np.linalg.norm(x)
        for chi in (1, 3, 8):
            cores, losses = from_vector(x, 2, chi)
            y = to_vector(cores)
            self.assertAlmostEqual(1-abs(np.vdot(x, y))**2, sum(losses), places=12)
            check_rows(right_canonical(cores))
            assert_allclose(to_vector(right_canonical(cores)), y, atol=1e-12)
            if chi == 8:
                assert_allclose(y, x, atol=1e-12)

    def test_unitary_columns_and_unused_register_labels(self):
        # A qutrit and a three-dimensional bond each occupy two qubits.
        rng = np.random.default_rng(415)
        x = rng.normal(size=27) + 1j*rng.normal(size=27)
        cores, _ = from_vector(x, 3, 3)
        for u, a in zip(unitaries(cores), right_canonical(cores)):
            left, d, right = a.shape
            assert_allclose(u.conj().T @ u, np.eye(16), rtol=0, atol=2e-12)
            expected = np.zeros((4, 4, left), dtype=complex)
            expected[:d, :right] = a.transpose(1, 2, 0)
            assert_allclose(u[:, :left], expected.reshape(16, left), atol=1e-12)
        y, leak = sequential(cores)
        self.assertLess(leak, 1e-22)
        assert_allclose(y, x/np.linalg.norm(x), atol=2e-12)

    def test_lipkin_block_projection_and_sweep(self):
        from dmrg_examples import lipkin_block
        # Chapter 12 uses a different Lipkin coupling and a larger system.
        # Reconstruct its even maximum-spin block in the Dicke basis.
        m = np.arange(0, 9, 2)
        links = np.sqrt((8-m[:-1])*(7-m[:-1])*(m[:-1]+1)*(m[:-1]+2))
        H = np.diag(m-4) - (1.2/14)*(np.diag(links, 1)+np.diag(links, -1))
        ground = lipkin_even_basis(8) @ np.linalg.eigh(H)[1][:, 0]
        matrix = ground.reshape(16, 16)
        weights = np.linalg.eigvalsh(matrix @ matrix.conj().T)[::-1]
        for row in lipkin_block():
            D = row["D"]
            assert_allclose(row["tail"], weights[D:].sum(), atol=2e-14)
            assert_allclose(row["success"], weights[:D].sum(), atol=2e-14)
            for key in ("svd_loss", "dmrg_loss"):
                self.assertGreaterEqual(row[key]+1.e-13, row["tail"])
            self.assertGreaterEqual(row["energy_error"], -1.e-12)

    def test_product_state_bit_order(self):
        target = np.eye(16)[0b1011]
        cores, _ = from_vector(target, 2, 1)
        y, leak = sequential(cores)
        self.assertEqual(leak, 0.)
        assert_allclose(y, target, atol=1e-12)


if __name__ == "__main__":
    # Also works under runpy in the chapter notebook, independently of argv.
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (Operators, Variational, Compression))
    if not unittest.TextTestRunner(verbosity=0, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("Section 3.9 checks failed")
