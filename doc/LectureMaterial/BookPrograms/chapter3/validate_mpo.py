"""Chapter 3 checks for MPOs, fermionic permutations and Pauli circuits.

Run python3 validate_mpo.py. Dense reference matrices are confined to
small examples. The 40-spin test uses only the sparse Pauli expansion.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "common")]
from dmrg_models import exact, make_model, matrix
from jordanwigner import JordanWigner
from line_gadgets import line_step, zz_rotation
from order_scan import minimizing_orders, scan
from pauli import PauliSum, string_matrix
from statevector import StateVector
from mpo_pauli import (mapped_pauli, max_difference, mpo_to_pauli, operator_ranks,
                       projected_jw)
from orbital_order import (adjacent_swaps, gadget_step, grouped_hubbard, hubbard_leakage,
                           reorder_circuit, reorder_pauli, reorder_state, sorted_terms,
                           spin_order, split_hubbard, step_cost)


# Number of Pauli words including any constant, qubit-cut ranks and CNOTs.
CASES = {"lipkin": (16, (4, 4, 4), 24),
         "pairing": (17, (4, 4, 4), 24),
         "heisenberg": (12, (4, 8, 4), 24),
         "hubbard": (29, (4, 6, 9, 10, 9, 6, 4), 104)}


def dense_ranks(H):
    """Group the input and output indices of each side of the cut together."""
    ranks = []
    left = 2
    while left < len(H):
        right = len(H) // left
        T = H.reshape(left, right, left, right).transpose(0, 2, 1, 3)
        ranks.append(np.linalg.matrix_rank(T.reshape(left**2, right**2), tol=1e-11))
        left *= 2
    return tuple(ranks)


def signed_permutation(order):
    """Direct determinant sign from inversions of the occupied modes."""
    n = len(order)
    P = np.zeros((2**n, 2**n))
    for col in range(2**n):
        bits = format(col, f"0{n}b")
        row = int("".join(bits[i] for i in order), 2)
        modes = [i for i in order if bits[i] == "1"]
        inversions = sum(i > j for k, i in enumerate(modes) for j in modes[k+1:])
        P[row, col] = (-1)**inversions
    return P


class PauliExpansion(unittest.TestCase):
    def test_mpo_and_independent_encodings(self):
        for name, (count, ranks, _) in CASES.items():
            with self.subTest(model=name):
                model = make_model(name)
                H = mpo_to_pauli(model.mpo)
                ref = matrix(model.mpo)
                self.assertEqual(H.n_strings(), count)
                self.assertLess(max_difference(H, mapped_pauli(model)), 1e-12)
                assert_allclose(H.matrix(), ref, atol=2e-12, rtol=0)
                self.assertEqual(operator_ranks(H), ranks)
                self.assertEqual(dense_ranks(ref), ranks)

    def test_projected_jordan_wigner(self):
        for name, params in [("lipkin", dict(eps=0.7, V=0.23, W=-0.5)),
                             ("pairing", dict(xi=1.2, g=0.3))]:
            model = make_model(name, **params)
            assert_allclose(projected_jw(model).matrix(), matrix(model.mpo), atol=1e-12)

    def test_open_and_single_bond(self):
        for name, params in [("heisenberg", dict(J=-1.2)), ("hubbard", dict(t=0.7, U=2.1))]:
            for L, periodic in [(4, False), (2, True)]:
                model = make_model(name, L, periodic=periodic, **params)
                assert_allclose(mapped_pauli(model).matrix(), matrix(model.mpo), atol=1e-12)

    def test_mixed_local_dimensions_and_complex_coefficients(self):
        # A non-Hermitian local factor detects conjugation errors in the Y trace.
        A = np.array([[0., 1.], [0., 0.]])
        B = string_matrix("YX")
        H = mpo_to_pauli([A[None, None], B[None, None]])
        self.assertEqual(H.terms, {"XYX": 0.5, "YYX": 0.5j})
        assert_allclose(H.matrix(), np.kron(A, B), atol=1e-13)

    def test_cancelling_paths(self):
        X, Z = string_matrix("X"), string_matrix("Z")
        H = mpo_to_pauli([np.array([[X, -X]]), np.array([[Z], [Z]])])
        self.assertEqual(H.n, 2)
        self.assertEqual(H.terms, {})
        self.assertEqual(operator_ranks(H), (0,))

    def test_sparse_chain(self):
        H = mpo_to_pauli(make_model("heisenberg", 40, periodic=False).mpo)
        self.assertEqual(H.weights(), {2: 3*39})
        self.assertEqual(operator_ranks(H), (4,) + (5,)*37 + (4,))

    def test_invalid_inputs(self):
        for mpo in ([], [np.zeros((1, 1, 3, 3))], [np.ones((1, 2, 2, 2))],
                    [np.zeros((1, 2, 2, 2)), np.ones((3, 1, 2, 2))]):
            with self.assertRaises(ValueError):
                mpo_to_pauli(mpo)
        with self.assertRaises(ValueError):
            max_difference(PauliSum.identity(2), PauliSum.identity(3))


class ModeOrdering(unittest.TestCase):
    def test_distinct_objectives(self):
        rows = scan()
        self.assertEqual(len(rows), 40320)
        mpo = minimizing_orders(rows, "operator_rank")
        logical = minimizing_orders(rows, "logical")
        self.assertEqual((len(mpo), len(logical)), (1280, 512))
        self.assertTrue(mpo.isdisjoint(logical))
        self.assertEqual(len(minimizing_orders(rows, "swap")), 256)
        self.assertEqual(len(minimizing_orders(rows, "parity")), 1536)
        with self.assertRaises(ValueError):
            minimizing_orders(rows, "order")

    def test_adjacent_set_and_signs(self):
        order = spin_order(4)
        self.assertEqual(order, (0, 2, 4, 6, 1, 3, 5, 7))
        self.assertEqual(len(adjacent_swaps(order)), 6)
        assert_array_equal(reorder_circuit((1, 0)).unitary(), signed_permutation((1, 0)))
        # Every occupation word in both parity sectors.
        P = signed_permutation(order)
        assert_array_equal(reorder_circuit(order).unitary(), P)
        assert_array_equal(reorder_circuit(order, fermionic=False).unitary(), abs(P))

    def test_ladder_operator_covariance(self):
        order = (2, 0, 3, 1)
        jw = JordanWigner(len(order))
        for new, old in enumerate(order):
            transformed = reorder_pauli(jw.annihilate(old), order)
            self.assertLess(max_difference(transformed, jw.annihilate(new)), 1e-13)

    def test_hubbard_both_orders(self):
        model = make_model("hubbard")
        A = mpo_to_pauli(model.mpo)
        order = spin_order(model.L)
        P = signed_permutation(order)
        B = mapped_pauli(model, order="spin")
        ref = P @ matrix(model.mpo) @ P.T
        assert_allclose(B.matrix(), ref, atol=1e-12)
        self.assertLess(max_difference(reorder_pauli(A, order), B), 1e-12)
        self.assertEqual(operator_ranks(B), dense_ranks(ref))
        self.assertEqual(operator_ranks(B), (4, 8, 7, 6, 7, 8, 4))
        self.assertEqual(step_cost(B)[1], 56)

    def test_plain_swap_preserves_probabilities_but_changes_energy(self):
        model = make_model("hubbard")
        B = mapped_pauli(model, order="spin")
        e0, psi = exact(model)
        order = spin_order(model.L)
        y = reorder_state(psi, order)
        z = reorder_state(psi, order, fermionic=False)
        assert_allclose(abs(y), abs(z), atol=1e-13)
        self.assertAlmostEqual(B.expectation(y).real, e0, places=11)
        self.assertAlmostEqual(B.expectation(z).real, 1.14930149076, places=9)
        self.assertAlmostEqual(abs(np.vdot(y, z))**2, 0.06324261418, places=9)

    def test_bad_permutation(self):
        for order in [(), (1, 1), (2, 0), (-1, 0)]:
            with self.assertRaises(ValueError):
                adjacent_swaps(order)


class Circuits(unittest.TestCase):
    def test_gadgets_against_ordered_rotations(self):
        # Use P^2=I directly. This includes the phase from an identity term.
        rng = np.random.default_rng(404)
        dt = 0.13
        for name, (_, _, cnot) in CASES.items():
            H = mpo_to_pauli(make_model(name).mpo)
            x = rng.normal(size=2**H.n) + 1j*rng.normal(size=2**H.n)
            x /= np.linalg.norm(x)
            y = x.copy()
            for word, c in H.terms.items():
                y = np.cos(c*dt)*y - 1j*np.sin(c*dt)*(string_matrix(word) @ y)
            assert_allclose(gadget_step(H, x, dt), y, atol=2e-12, rtol=0)
            self.assertEqual(step_cost(H)[1], cnot)

    def test_physical_factor_order(self):
        A = sorted_terms(mpo_to_pauli(make_model("hubbard").mpo))
        order = spin_order(4)
        B = reorder_pauli(A, order)
        x = np.eye(256)[0b10011001]
        y = reorder_state(x, order)
        target = reorder_state(gadget_step(A, x, 0.1), order)
        assert_allclose(gadget_step(B, y, 0.1), target, atol=2e-12, rtol=0)
        # Resorting the transformed terms changes the physical product formula.
        self.assertGreater(np.linalg.norm(gadget_step(sorted_terms(B), y, 0.1)-target), 0.01)

    def test_grouped_hops_conserve_charge(self):
        model = make_model("hubbard")
        initial = np.eye(256)[0b10011001]
        for key, order in [("site", tuple(range(8))), ("spin", spin_order(4))]:
            H = mapped_pauli(model, order=key)
            G = grouped_hubbard(H)
            self.assertLess(max_difference(G, H), 1e-12)
            x = reorder_state(initial, order)
            self.assertLess(hubbard_leakage(gadget_step(G, x, 0.1), order), 1e-21)
            # Separating X and Y partners can violate particle-number symmetry.
            split = split_hubbard(H)
            self.assertLess(max_difference(split, H), 1e-12)
            self.assertGreater(hubbard_leakage(gadget_step(split, x, 0.1), order), 1e-8)


class LineCircuits(unittest.TestCase):
    def check_line(self, circuit, expected):
        pairs = [g for g in circuit.gates if len(g.qubits) > 1]
        self.assertEqual(len(pairs), expected)
        for g in pairs:
            self.assertEqual((g.name, len(g.controls), len(g.targets)), ("X", 1, 1))
            self.assertEqual(abs(g.targets[0] - g.controls[0]), 1)

    def test_remote_zz(self):
        n, theta = 5, -0.31
        for p, q in [(1, 2), (0, 2), (1, 4), (0, 4)]:
            # The phase depends only on the two endpoint bits. Checking
            # the full unitary also checks every spectator configuration.
            bits = [format(k, f"0{n}b") for k in range(2**n)]
            signs = np.array([1 if b[p] == b[q] else -1 for b in bits])
            reference = np.diag(np.exp(-1j * theta * signs))
            d = q - p
            for method, cost in [("swap", 2 + 6*(d-1)), ("parity", 4*d - 2)]:
                circuit = zz_rotation(n, p, q, theta, method=method)
                self.check_line(circuit, cost)
                assert_allclose(circuit.unitary(), reference, atol=1e-12, rtol=0)

    def test_spin_major_step(self):
        H = grouped_hubbard(mapped_pauli(make_model("hubbard"), order="spin"))
        rng = np.random.default_rng(405)
        x = rng.normal(size=256) + 1j*rng.normal(size=256)
        x /= np.linalg.norm(x)
        dt = 0.11
        phase = np.exp(-1j * dt * H.terms["I"*H.n])
        ref = gadget_step(H, x, dt)
        for method, cost in [("swap", 128), ("parity", 104)]:
            circuit = line_step(H, dt, method=method)
            self.check_line(circuit, cost)
            y = circuit.run(StateVector(H.n, x)).psi
            assert_allclose(phase*y, ref, atol=2e-12, rtol=0)


if __name__ == "__main__":
    # runpy executes inside the chapter notebook, with unrelated process arguments.
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (PauliExpansion, ModeOrdering, Circuits, LineCircuits))
    if not unittest.TextTestRunner(verbosity=0, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("Chapter 3 MPO and mode-ordering checks failed")
