"""Independent checks for TEBD and the matched Chapter 4 circuits.

Run python3 validate_tebd.py or execute through the chapter notebook.
Only small-system checks construct state vectors or Hamiltonian matrices.
"""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here)] + [str(here.parent / sub) for sub in
                              ("chapter3", "common")]
from dmrg import solve
from dmrg_models import make_model, matrix
from mps_tools import sequential, to_vector
from mpo_pauli import mapped_pauli, max_difference
from pauli import PauliSum, strings_commute
from statevector import StateVector
from tebd import TEBD
from tebd_examples import chain_trace, compare_traces, two_time_loss
from tebd_models import layers, schedule, step_circuit


MODELS = ("lipkin", "pairing", "heisenberg", "hubbard")


def initial(model, start=None):
    """Independent tensor-product construction, with site zero on the left."""
    x = np.ones(1, complex)
    for s in model.start if start is None else start:
        x = np.kron(x, np.eye(model.d)[s])
    return x


def dense_action(H, x, time):
    """Exact spectral reference, retaining the phase."""
    e, Q = np.linalg.eigh(H)
    return Q @ (np.exp(-1j*time*e) * (Q.conj().T @ x))


def evolve(state, gates, steps=1):
    for _ in range(steps):
        for i, j, U in gates:
            state.apply(i, j, U)
    return state


def exchange(theta):
    """Number-conserving oscillation between the two states 01 and 10."""
    U = np.eye(4, dtype=complex)
    U[1, 1] = U[2, 2] = np.cos(theta)
    U[1, 2] = U[2, 1] = -1j*np.sin(theta)
    return U


class Hamiltonians(unittest.TestCase):
    def test_four_decompositions(self):
        for name in MODELS:
            m = make_model(name)
            total = np.zeros((m.d**m.L,)*2, complex)
            for layer in layers(m):
                seen = set()
                for i, j, h, H in layer:
                    sites = {i} if j is None else {i, j}
                    self.assertFalse(seen & sites)
                    seen.update(sites)
                    self.assertEqual(h.shape, (m.d**len(sites),)*2)
                    assert_allclose(h, h.conj().T, rtol=0, atol=1e-13)
                    # One Pauli rotation per word is exact for a commuting group.
                    self.assertTrue(all(strings_commute(a, b)
                                        for a, b in combinations(H.terms, 2)))
                    total += H.matrix()
            assert_allclose(total, matrix(m.mpo), atol=2e-12, rtol=0)

    def test_other_sizes_boundaries_and_couplings(self):
        for name, params in [("lipkin", dict(eps=0.7, V=-0.8, W=0.3)),
                             ("pairing", dict(xi=0.4, g=1.3)),
                             ("heisenberg", dict(J=-0.8)),
                             ("hubbard", dict(t=0.9, U=3.2))]:
            for L, ring in [(2, True), (6, False), (6, True)]:
                m = make_model(name, L, periodic=ring, **params)
                ref = mapped_pauli(m)
                total = PauliSum(n_qubits=ref.n)
                for layer in layers(m):
                    for _, _, _, H in layer:
                        total = total + H
                self.assertLess(max_difference(total, ref), 1e-12)

    def test_zero_hamiltonian(self):
        m = make_model("hubbard", t=0, U=0)
        circuit, phase = step_circuit(m, 0.2)
        self.assertEqual(len(circuit.gates), 0)
        self.assertEqual(phase, 1)
        self.assertFalse(schedule(m, 0.2))

    def test_scalar_phase_and_cnot_counts(self):
        # Identity coefficients include diagonal pairing and onsite repulsion.
        expected = {"lipkin": (0., 24, 40), "pairing": (5., 24, 40),
                    "heisenberg": (0., 24, 36), "hubbard": (4., 104, 144)}
        dt = 0.17
        for name, (shift, lie, strang) in expected.items():
            for order, count in [(1, lie), (2, strang)]:
                circ, phase = step_circuit(make_model(name), dt, order)
                self.assertAlmostEqual(phase, np.exp(-1j*dt*shift), places=13)
                self.assertEqual(sum(g.name == "X" and len(g.controls) == 1
                                     for g in circ.gates), count)

    def test_invalid_steps(self):
        m = make_model("pairing")
        for build in (step_circuit, schedule):
            for dt, order in [(np.nan, 1), (np.inf, 2), (0.1j, 1), (0.1, 3),
                              (0.1, False), (0.1, 1.5)]:
                with self.assertRaises(ValueError):
                    build(m, dt, order=order)


class StateUpdates(unittest.TestCase):
    def test_one_split_fidelity_and_entropy(self):
        m, theta = make_model("heisenberg", 2), 0.31
        U = exchange(theta)
        full = TEBD(m, None).apply(0, 1, U)
        cut = TEBD(m, 1).apply(0, 1, U)
        p = np.array([np.cos(theta)**2, np.sin(theta)**2])
        assert_allclose(full.weights(1), p, rtol=0, atol=1e-13)
        self.assertAlmostEqual(full.entropy(1), -p @ np.log2(p), places=12)
        assert_allclose(cut.losses, [p[1]], rtol=0, atol=1e-13)
        self.assertAlmostEqual(abs(np.vdot(U @ initial(m), to_vector(cut.cores)))**2,
                               1-cut.losses[0], places=12)

    def test_losses_do_not_add_across_time(self):
        # Each cap-one update returns |01>. The coherent reference keeps
        # rotating, so the sum of the two local tails can underestimate 1-F.
        m, theta = make_model("heisenberg", 2), 0.24
        state = evolve(TEBD(m, 1), [(0, 1, exchange(theta))], steps=2)
        full = exchange(2*theta) @ initial(m)
        loss = 1 - abs(np.vdot(full, to_vector(state.cores)))**2
        self.assertAlmostEqual(loss, np.sin(2*theta)**2, places=12)
        self.assertGreater(loss, sum(state.losses))

    def test_no_truncation_while_routing(self):
        # Crossing two entangled pairs can require rank four temporarily.
        # A product of Z rotations on the endpoints must preserve both pairs.
        m = make_model("heisenberg")
        state = TEBD(m, 2)
        for i in (0, 2):
            state.apply(i, i+1, exchange(np.pi/4))
        before = to_vector(state.cores)
        Z = np.diag([1., -1.])
        state.apply(0, 3, np.kron(Z, Z))
        after = np.kron(np.kron(Z, np.eye(4)), Z) @ before
        assert_allclose(to_vector(state.cores), after, atol=2e-12, rtol=0)
        self.assertLess(sum(state.losses), 1e-20)
        self.assertLessEqual(max(a.shape[2] for a in state.cores), 2)

    def test_boundary_fermion_sign(self):
        # One up-spin hop from site 3 to site 0 through three interior
        # fermions gives +t in H, hence -i sin(t dt) in the evolved state.
        m = make_model("hubbard", t=0.7)
        start, dt = [0, 3, 1, 2], 0.23
        i, j, gate = next(g for g in schedule(m, dt, order=1) if g[:2] == (0, 3))
        state = TEBD(m, None, start=start).apply(i, j, gate)
        a = m.couplings["t"] * dt
        ref = np.cos(a)*initial(m, start) - 1j*np.sin(a)*initial(m, [2, 3, 1, 0])
        assert_allclose(to_vector(state.cores), ref, rtol=0, atol=2e-12)

    def test_canonical_form_and_charge_flow(self):
        for name in MODELS:
            m = make_model(name)
            state = evolve(TEBD(m, 2), schedule(m, 0.16), steps=2)
            self.assertAlmostEqual(np.linalg.norm(to_vector(state.cores)), 1., places=11)
            self.assertTrue(all(0 <= loss < 1 for loss in state.losses))
            for k, A in enumerate(state.cores):
                left, _, right = A.shape
                self.assertLessEqual(max(left, right), 2)
                if k < state.center:
                    B = A.reshape(-1, right)
                    assert_allclose(B.conj().T @ B, np.eye(right), atol=1e-11, rtol=0)
                if k > state.center:
                    B = A.reshape(left, -1)
                    assert_allclose(B @ B.conj().T, np.eye(left), atol=1e-11, rtol=0)
                for a, s, b in np.argwhere(abs(A) > 1e-12):
                    q = state.bonds[k][a] + m.charges[s]
                    cyclic = m.mod > 0
                    q[cyclic] %= m.mod[cyclic]
                    np.testing.assert_array_equal(q, state.bonds[k+1][b])
            np.testing.assert_array_equal(state.bonds[-1][0], m.target)

    def test_diagnostics_against_dense_state(self):
        for name in MODELS:
            m = make_model(name)
            state = evolve(TEBD(m, 3), schedule(m, 0.17))
            x = to_vector(state.cores)
            for k in range(1, m.L):
                p = np.linalg.svd(x.reshape(m.d**k, -1), compute_uv=False)**2
                p = p[p > 1e-25]
                self.assertAlmostEqual(state.entropy(k), -p @ np.log2(p), places=10)
            O = np.diag(np.arange(m.d))
            for k in range(m.L):
                T = np.moveaxis(x.reshape((m.d,)*m.L), k, 0).reshape(m.d, -1)
                self.assertAlmostEqual(state.local(k, O), np.vdot(T, O @ T), places=11)
            assert_allclose(to_vector(state.cores), x, atol=1e-12, rtol=0)

    def test_trace_refinement(self):
        coarse = chain_trace(L=6, chi=4, dt=.1, steps=3)
        fine = chain_trace(L=6, chi=4, dt=.05, steps=6)
        differences = [abs(a["signed_sz"] - b["signed_sz"])
                       for a, b in zip(coarse, fine[::2])]
        result = compare_traces(coarse, fine, tol=0.)
        self.assertEqual(result["first_above"], .1)
        self.assertEqual(result["final_spin"], differences[-1])
        self.assertEqual(result["max_spin"], max(differences))
        self.assertIsNone(compare_traces(fine, fine)["first_above"])
        for bad in (fine[:-1], chain_trace(L=6, chi=2, dt=.05, steps=6),
                    chain_trace(L=6, chi=4, dt=.08, steps=6)):
            with self.assertRaises(ValueError):
                compare_traces(coarse, bad)

    def test_large_chain_without_vector(self):
        m = make_model("heisenberg", 40, periodic=False)
        state = evolve(TEBD(m, 4), schedule(m, 0.13))
        n = np.diag([0., 1.])
        self.assertAlmostEqual(sum(state.local(k, n) for k in range(m.L)), 20., places=10)
        self.assertLessEqual(state.entropy(20), 2+1e-12)
        self.assertGreater(state.entropy(20), 0.)

    def test_invalid_state_and_gates(self):
        m = make_model("pairing")
        for chi in (0, -1, True, 1.1):
            with self.assertRaises(ValueError):
                TEBD(m, chi)
        with self.assertRaises(ValueError):
            TEBD(m, 2, start=[1, 0, 0, 0])
        state = TEBD(m, 2)
        for gate in [(0, None, np.array([[0., 1.], [1., 0.]])), (0, None, 2*np.eye(2)),
                     (0, 2, np.eye(2)), (1, 1, np.eye(4)), (0, 4, np.eye(4))]:
            with self.assertRaises(ValueError):
                state.apply(*gate)

    def test_invalid_dmrg_input(self):
        m = make_model("pairing", g=0.3)
        result = solve(m, chi=4)
        with self.assertRaises(ValueError):
            TEBD.from_dmrg(m, 2, result)  # input exceeds the requested cap
        with self.assertRaises(ValueError):
            TEBD.from_dmrg(make_model("lipkin"), 4, result)  # wrong sector
        bad = deepcopy(result)
        bad.bonds[2][0, 0] += 1
        with self.assertRaises(ValueError):
            TEBD.from_dmrg(m, 4, bad)
        bad = deepcopy(result)
        bad.cores[-1] *= 2
        bad.cores[0] /= 2   # same vector but no longer right canonical
        with self.assertRaises(ValueError):
            TEBD.from_dmrg(m, 4, bad)


class Dynamics(unittest.TestCase):
    def test_adaptive_and_shared_block_bases(self):
        for prior in (0., .25, .5, .75, 1.):
            blocks, mean, separate, shared = two_time_loss(prior=prior)
            w = np.sin(.2)**2
            assert_allclose(blocks[0], np.diag([1-w, w]), atol=1e-13)
            assert_allclose(blocks[1], np.diag([w, 1-w]), atol=1e-13)
            assert_allclose(separate, w)
            assert_allclose(shared, w + min(prior, 1-prior)*(1-2*w))
            if prior == .5:
                assert_allclose(mean, np.eye(2)/2, atol=1e-13)

    def test_correlated_pairing_quench(self):
        # Use the Chapter 3 preparation on the circuit side. TEBD starts
        # directly from the tensors, keeping their symmetry labels.
        result = solve(make_model("pairing", g=0.3), chi=4)
        m = make_model("pairing", g=1.)
        state = TEBD.from_dmrg(m, 4, result)
        x, leak = sequential(result.cores)
        self.assertLess(leak, 1e-20)
        self.assertGreater(state.entropy(2), 0.)
        assert_allclose(to_vector(state.cores), x, atol=1e-12, rtol=0)
        for a, b in zip(state.cores + state.bonds, result.cores + result.bonds):
            self.assertFalse(np.shares_memory(a, b))
        dt = 0.1
        gates = schedule(m, dt)
        circ, phase = step_circuit(m, dt)
        ref = StateVector(circ.n, x)
        for _ in range(3):
            evolve(state, gates)
            circ.run(ref)
            ref.psi *= phase
            assert_allclose(to_vector(state.cores), ref.psi, atol=2e-11, rtol=0)
        assert_allclose(to_vector(result.cores), x, atol=1e-12, rtol=0)

    def test_multistep_equivalence_including_phase(self):
        for name in MODELS:
            for order in (1, 2):
                with self.subTest(model=name, order=order):
                    m = make_model(name)
                    circ, phase = step_circuit(m, 0.18, order=order)
                    gates = schedule(m, 0.18, order=order)
                    state = TEBD(m, None)
                    ref = StateVector(circ.n, initial(m))
                    for _ in range(3):
                        ref = circ.run(ref)
                        ref.psi *= phase
                        evolve(state, gates)
                        assert_allclose(to_vector(state.cores), ref.psi, atol=2e-11, rtol=0)

    def test_six_site_long_range(self):
        for name in MODELS:
            m = make_model(name, 6)
            circ, phase = step_circuit(m, -0.13)
            ref = phase * circ.run(StateVector(circ.n, initial(m))).psi
            state = evolve(TEBD(m, None), schedule(m, -0.13))
            assert_allclose(to_vector(state.cores), ref, atol=2e-11, rtol=0)

    def test_symmetric_reversibility(self):
        for name in MODELS:
            m = make_model(name)
            state = TEBD(m, None)
            for dt in (0.13, -0.13):
                evolve(state, schedule(m, dt, order=2))
            assert_allclose(to_vector(state.cores), initial(m), atol=2e-11, rtol=0)

    def test_convergence_at_fixed_time(self):
        # At fixed final time, halving dt reduces first- and second-order
        # vector errors by factors close to 2 and 4. Compare against exp(-iTH).
        T = 0.4
        for name in MODELS:
            m = make_model(name)
            x = initial(m)
            exact = dense_action(matrix(m.mpo), x, T)
            for order in (1, 2):
                errors = []
                for count in (4, 8):
                    circ, phase = step_circuit(m, T/count, order=order)
                    sv = StateVector(circ.n, x)
                    for _ in range(count):
                        circ.run(sv)
                    errors.append(np.linalg.norm(phase**count*sv.psi-exact))
                self.assertAlmostEqual(errors[0]/errors[1], 2**order, delta=0.3)


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (Hamiltonians, StateUpdates, Dynamics))
    if not unittest.TextTestRunner(verbosity=0, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("TEBD checks failed")
