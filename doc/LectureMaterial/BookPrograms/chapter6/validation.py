"""Chapter 6: independent checks of the revised mathematical and software claims.

Run with NumPy and matplotlib only. Covers analytic derivatives, marginal
reconstruction, grouped measurement variance, circuit equivalence/rejection,
Hubbard degeneracy, Lipkin parity, ADAPT stopping, and weighted QAOA.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from pauli import PauliSum
from vqe import VQE, ProductState, HardwareEfficient, PauliRotationAnsatz
from vqe_measurement import marginal_energy
from pauli_circuits import measurement_variances
from qpe_models import book_models, hubbard_ring_spin_major
from vqe_models import hva_generators, pair_generator
from adapt_vqe import AdaptVQE
from qaoa_basics import QAOA, maxcut_hamiltonian, qubo_to_ising, ising_hamiltonian
from fockspace import FockSpace


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid or unsupported input was accepted")


def reduced(psi, q, n):
    # Partial trace implemented independently of the measurement reconstruction.
    a = np.moveaxis(psi.reshape([2] * n), q, 0).reshape(2, -1)
    return a @ a.conj().T


def exp_apply(G, theta, psi):
    w, U = np.linalg.eigh(G)
    return U @ (np.exp(-1j * theta * w) * (U.conj().T @ psi))


def main():
    rng = np.random.default_rng(707)
    # Shared angles: E = cos(theta)^n, with an independently known derivative.
    for n in (2, 3, 4):
        v = VQE(PauliSum({"Z" * n: 1}), ProductState(n, shared=True))
        for t in (0.23, 0.71, 1.2):
            expected = -n * np.sin(t) * np.cos(t) ** (n - 1)
            assert abs(v.gradient([t])[0] - expected) < 1e-11
    # Imaginary coefficient fixes the sign of C in the trigonometric proof.
    ref = np.array([1, 1j]) / np.sqrt(2)
    ans = PauliRotationAnsatz(1, ref, [PauliSum({"Z": 0.5, "I": 1.3})])
    v = VQE(PauliSum({"X": 1}), ans)
    assert abs(v.energy([0.37]) + np.sin(0.37)) < 1e-12
    assert abs(v.gradient([0.37])[0] + np.cos(0.37)) < 1e-10
    # Noncommuting generator sequence: derivative from propagated state tangents.
    gens = [pair_generator(2, 0, 1), PauliSum({"XI": 0.5}), PauliSum({"IZ": 0.5})]
    ref = rng.normal(size=4) + 1j * rng.normal(size=4); ref /= np.linalg.norm(ref)
    ans = PauliRotationAnsatz(2, ref, gens)
    H = PauliSum({"ZZ": 0.4, "YX": 0.7, "IX": -0.2})
    theta = np.array([0.31, -0.7, 0.2]); psi = ans.state(theta)
    derivatives = []
    for k in range(3):
        tangent = ref.copy()
        for j, gen in enumerate(gens):
            tangent = exp_apply(gen.matrix(), theta[j], tangent)
            if j == k:
                tangent = -1j * gen.matrix() @ tangent
        derivatives.append(2 * np.vdot(tangent, H.matrix() @ psi).real)
    assert np.max(np.abs(VQE(H, ans).gradient(theta) - derivatives)) < 1e-10
    print("Analytic shared-angle, complex-phase and propagated-state gradients passed")

    # Exact marginals give a positive product density matrix and a global bound.
    for n in (2, 3):
        for _ in range(8):
            psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
            psi /= np.linalg.norm(psi)
            H = PauliSum({"".join(rng.choice(list("IXYZ"), n)): float(rng.normal()) for _ in range(12)}, n)
            rho = np.array([[1.]])
            for q in range(n):
                rho = np.kron(rho, reduced(psi, q, n))
            reconstructed = marginal_energy(H, psi)
            assert abs(reconstructed - np.trace(H.matrix() @ rho).real) < 1e-11
            assert reconstructed >= np.linalg.eigvalsh(H.matrix())[0] - 1e-11
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert abs(marginal_energy(PauliSum({"ZZ": 1}), bell)) < 1e-12
    # Joint ZZ readout: each individual Z fluctuates, but Z0-Z1 has zero variance.
    H = PauliSum({"ZI": 1, "IZ": -1})
    assert sum(v for _, _, v in measurement_variances(H, bell)) < 1e-12
    assert np.var([2., 0., 0., -2.]) > 0  # independence would discard the cancellation
    print("Product-marginal identity, variational bound and grouped covariance passed")

    # Compilation must preserve the state, or explicitly refuse unsupported cases.
    ans = PauliRotationAnsatz(2, "10", [pair_generator(2, 0, 1)])
    assert np.allclose(ans.circuit([0.31]).run().psi, ans.state([0.31]), atol=1e-12)
    ans_phase = PauliRotationAnsatz(1, [1j, 0], [PauliSum({"X": 0.7, "I": 0.2})])
    assert abs(np.vdot(ans_phase.state([0.4]), ans_phase.circuit([0.4]).run().psi)) > 1 - 1e-12
    rejects(lambda: PauliRotationAnsatz(1, [1, 1], []))
    rejects(lambda: PauliRotationAnsatz(1, "0", [PauliSum({"X": 1j})]))
    rejects(lambda: PauliRotationAnsatz(2, bell, []).circuit([]))
    rejects(lambda: PauliRotationAnsatz(1, "0", [PauliSum({"X": 1, "Z": 1})]).circuit([0.3]))
    rejects(lambda: ans.state([]))
    rejects(lambda: ProductState(2).state([0.1]))
    rejects(lambda: HardwareEfficient(1, 2, "ring"))
    rejects(lambda: QAOA(PauliSum({"X": 1}), 1))
    rejects(lambda: QAOA(PauliSum({"Z": 1}), 1).state([0.2]))
    rejects(lambda: VQE(PauliSum({"Z": 1j}), ProductState(1)))
    rejects(lambda: VQE(PauliSum({"Z": 1}), ProductState(1), shots=0))
    fallback = PauliRotationAnsatz(2, "00", [PauliSum({"ZI": 0.3, "IZ": 0.7})])
    rejects(lambda: VQE(PauliSum({"XX": 1}), fallback, shots=100).gradient([0.3]))
    print("Circuit compilation and invalid-input checks passed")

    # Independent sector counting: free Hubbard N=4 has six ground states, Sz=0 four.
    _, H = hubbard_ring_spin_major(U=0)
    idx = FockSpace(8).sector(4)
    sz0 = [i for i in idx if format(i, "08b")[:4].count("1") == 2]
    degeneracies = []
    for sector in (idx, sz0):
        w = np.linalg.eigvalsh(H.matrix()[np.ix_(sector, sector)])
        degeneracies.append(int(np.sum(abs(w - w[0]) < 1e-9)))
    assert degeneracies == [6, 4]
    H = book_models()[0][1]
    parity = np.diag([(-1)**format(i, "04b").count("1") for i in range(16)])
    # Explicit symmetric Dicke basis isolates J=2 without relying on full-spectrum ordering.
    D = np.zeros((16, 5))
    for k in range(5):
        indices = [i for i in range(16) if format(i, "04b").count("1") == k]
        D[indices, k] = 1 / np.sqrt(len(indices))
    w, U = np.linalg.eigh(D.T @ H.matrix() @ D)
    excited = D @ U[:, 1]
    assert abs(w[1] + 2.9860679775) < 1e-9
    assert abs(np.vdot(excited, parity @ excited) + 1) < 1e-12
    generators, _ = hva_generators(H, 2)
    for gen in generators:
        assert np.linalg.norm(gen.matrix() @ parity - parity @ gen.matrix()) < 1e-12
    ans = PauliRotationAnsatz(4, "0000", generators)
    assert abs(np.vdot(excited, ans.state(rng.normal(size=ans.n_params)))) < 1e-12
    print("Hubbard degeneracies [6, 4]; first Lipkin J=2 excitation", round(w[1], 8), "has odd parity")

    # Distinguish a first-order pool trap, a hard operator budget and an empty pool.
    trap = AdaptVQE(PauliSum({"Z": 1}), "0", [PauliSum({"X": 1})])
    trap.run()
    assert trap.stop_reason == "pool_gradient_threshold" and abs(trap.energies[-1] - 1) < 1e-12
    capped = AdaptVQE(PauliSum({"X": 1}), "0", [PauliSum({"Y": 1})])
    capped.run(max_ops=0)
    assert capped.stop_reason == "operator_limit" and capped.final_gradient_norm > 1
    empty = AdaptVQE(PauliSum({"Z": 1}), "0", [])
    empty.run()
    assert empty.stop_reason == "empty_pool"
    print("ADAPT threshold, operator-limit and empty-pool statuses passed")

    # A mean cut of three is impossible as an individual outcome on the ring.
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    ring = QAOA(maxcut_hamiltonian(4, edges), 1)
    angles = [np.pi/4, np.pi/8]
    prob = ring.distribution(angles)
    assert np.isclose(ring.expectation(angles), 3)
    assert np.isclose(prob[0b0101] + prob[0b1010], 17/32)
    assert 1 - (15/32)**3 < 0.95 < 1 - (15/32)**4
    for bad in (True, 0, -1, 2.5):
        rejects(lambda: ring.sample(bad, angles))
    rejects(lambda: ring.sample(5))
    strings = ring.sample(1000, angles, rng=17)
    assert strings == ring.sample(1000, angles, rng=17)
    assert len(strings) == 1000 and all(len(z) == 4 for z in strings)
    cuts = [sum(z[i] != z[j] for i, j in edges) for z in strings]
    assert set(cuts) == {0, 2, 4}
    np.testing.assert_array_equal(cuts, [ring.diag[int(z, 2)] for z in strings])
    print("Ring readout, mean and fraction optimal", np.mean(cuts), cuts.count(4)/len(cuts))

    # Weighted QAOA: the optimum gamma is outside [0,2*pi), so unconditional
    # wrapping changes the returned state. Return value must describe that state.
    weighted = QAOA(maxcut_hamiltonian(2, [(0, 1)], {(0, 1): 0.1}), 1)
    angles, F = weighted.optimize(restarts=3)
    assert abs(F - 0.1) < 1e-8
    assert abs(weighted.expectation(angles) - F) < 1e-12
    for n in (2, 3, 4):
        Q = rng.normal(size=(n, n))  # deliberately nonsymmetric
        J, h, c = qubo_to_ising(Q)
        diag = np.diag(ising_hamiltonian(n, J, h).matrix()).real + c
        for i in range(2**n):
            x = np.array(list(map(int, format(i, f"0{n}b"))))
            assert abs(x @ Q @ x - diag[i]) < 1e-11
    rejects(lambda: qubo_to_ising([[1, 2, 3]]))
    print("Weighted QAOA optimum", F, "; nonsymmetric QUBO mappings passed")
    print("All chapter-6 independent validation checks passed")


if __name__ == "__main__":
    main()
