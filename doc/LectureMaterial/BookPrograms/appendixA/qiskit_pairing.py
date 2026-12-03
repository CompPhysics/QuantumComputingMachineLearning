"""Appendix A, Sec. A.6: VQE for the pairing model with Qiskit (qiskit 2.6,
qiskit-aer 0.18, qiskit-ibm-runtime 0.52 for the device model).

* the Hamiltonian written directly as a ``SparsePauliOp`` in both encodings and
  checked against the notes' Pauli sums;
* the pair-excitation ansatz as ``PauliEvolutionGate``s with ``Parameter``s;
* the energy from ``StatevectorEstimator``, minimized with SciPy's BFGS and
  the four-term parameter-shift rule, all shifted circuits in one batched job
  (Table A.pairing);
* the circuits transpiled to CNOT, R_z, sqrt(X) and X, and their CNOT counts
  (Table A.pairinggates);
* the optimized circuit of the compact encoding with shots and with the noise
  models of two IBM processors (``FakeManilaV2``, ``FakeTorino``), through
  the primitives interface that a real backend uses (Table A.pairingnoise).

Needs:  pip install qiskit qiskit-aer qiskit-ibm-runtime scipy.   About half a minute.
"""
import sys, pathlib, warnings
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from tutorial_models import (pairing_compact, pairing_orbital, pair_generator, orbital_pair_generator,
                             sector_ground, E_PAIRING_L2, E_UCCD_L4)
from own_pairing import pair_list, G_VALUES

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qiskit.primitives import StatevectorEstimator
    from scipy.optimize import minimize
    from qiskit_basics import to_qiskit
    HAVE_QISKIT = True
except ImportError:
    HAVE_QISKIT = False


# -------------------------------------------------------------- Hamiltonians
def hamiltonian_compact(L, g=1.0, xi=1.0):
    """Eq. (3.jwpairingcompact): sum_p [xi p - g/4](I - Z_p) - (g/4) sum_{p<q} (X_p X_q + Y_p Y_q)."""
    terms = []
    for p in range(L):
        c = xi * p - g / 4
        terms += [("", [], c), ("Z", [p], -c)]
        for q in range(p + 1, L):
            terms += [("XX", [p, q], -g / 4), ("YY", [p, q], -g / 4)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=L).simplify()


def hamiltonian_orbital(L, g=1.0, xi=1.0):
    """One qubit per spin-orbital, level p with spin s on qubit 2p + s:
    the diagonal part of Eq. (3.jwpairingdiag) and, for every pair of levels,
    the eight strings of weight four of the pair transfer."""
    terms = []
    for p in range(L):
        up, dn = 2 * p, 2 * p + 1
        # xi p (n_up + n_dn) - (g/2) n_up n_dn  with  n = (I - Z)/2
        terms += [("", [], xi * p - g / 8), ("Z", [up], -xi * p / 2 + g / 8),
                  ("Z", [dn], -xi * p / 2 + g / 8), ("ZZ", [up, dn], -g / 8)]
        for q in range(p + 1, L):
            sites = [up, dn, 2 * q, 2 * q + 1]
            for label, sign in (("XXXX", 1), ("XXYY", -1), ("XYXY", 1), ("XYYX", 1),
                                ("YXXY", 1), ("YXYX", 1), ("YYXX", -1), ("YYYY", 1)):
                terms.append((label, sites, -sign * g / 16))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=2 * L).simplify()


# -------------------------------------------------------------------- ansatz
def ansatz_circuit(L, n_pairs, encoding="compact", ansatz="uccd"):
    """X gates for the reference determinant, then one PauliEvolutionGate
    exp(-i theta_k G_k) per pair (i, a)."""
    pairs = pair_list(L, n_pairs, ansatz)
    theta = ParameterVector("theta", len(pairs))
    n = L if encoding == "compact" else 2 * L
    qc = QuantumCircuit(n)
    qc.x(range(n_pairs if encoding == "compact" else 2 * n_pairs))
    for k, (i, a) in enumerate(pairs):
        G = pair_generator(n, i, a) if encoding == "compact" else orbital_pair_generator(n, i, a)
        qc.append(PauliEvolutionGate(to_qiskit(G), time=theta[k]), range(n))
    return qc


BASIS = ["cx", "rz", "sx", "x"]


def compiled(qc, optimization_level=1):
    """The circuit in the gate set {CNOT, R_z, sqrt(X), X} with all-to-all
    connectivity, parameters kept symbolic.  Transpiling once before the
    optimization loop matters: the simulator then applies elementary gates
    instead of exponentiating the generators at every energy evaluation."""
    return transpile(qc, basis_gates=BASIS, optimization_level=optimization_level, seed_transpiler=1)


# ----------------------------------------------------------------------- VQE
class Energy:
    """Energy and four-term parameter-shift gradient (generators with the
    eigenvalues -1, 0, 1; Eq. 7.generalshift), one batched job per gradient."""
    SHIFTS = np.array([(2 * mu - 1) * np.pi / 4 for mu in range(1, 5)])
    WEIGHTS = np.array([(-1) ** (mu - 1) / (8 * np.sin((2 * mu - 1) * np.pi / 8) ** 2) for mu in range(1, 5)])

    def __init__(self, circuit, hamiltonian, estimator=None):
        self.circuit, self.H = circuit, hamiltonian
        self.estimator = StatevectorEstimator() if estimator is None else estimator
        self.n_energy = 0

    def __call__(self, theta):
        self.n_energy += 1
        return float(self.estimator.run([(self.circuit, self.H, np.asarray(theta, dtype=float))]).result()[0].data.evs)

    def gradient(self, theta):
        theta = np.asarray(theta, dtype=float)
        n = len(theta)
        points = np.array([theta + s * np.eye(n)[k] for k in range(n) for s in self.SHIFTS])
        self.n_energy += len(points)
        evs = self.estimator.run([(self.circuit, self.H, points)]).result()[0].data.evs
        return evs.reshape(n, 4) @ self.WEIGHTS


def vqe_pairing(L=4, n_pairs=2, g=1.0, encoding="compact", ansatz="uccd"):
    """Returns (energy, angles, number of energy evaluations, overlap with the exact ground state)."""
    H = hamiltonian_compact(L, g) if encoding == "compact" else hamiltonian_orbital(L, g)
    qc = compiled(ansatz_circuit(L, n_pairs, encoding, ansatz))
    energy = Energy(qc, H)
    res = minimize(energy, np.zeros(qc.num_parameters), jac=energy.gradient, method="BFGS", options={"gtol": 1e-8})
    book_H = pairing_compact(L, g) if encoding == "compact" else pairing_orbital(L, g)
    _, exact = sector_ground(book_H, n_pairs if encoding == "compact" else 2 * n_pairs)
    psi = Statevector(qc.assign_parameters(res.x)).reverse_qargs().data          # the notes' qubit order
    return float(res.fun), res.x, energy.n_energy, abs(np.vdot(exact, psi)) ** 2


def cnot_count(L, n_pairs, encoding, ansatz, optimization_level=3):
    """CNOTs after transpilation to {cx, rz, sx, x} with all-to-all connectivity."""
    tqc = compiled(ansatz_circuit(L, n_pairs, encoding, ansatz), optimization_level)
    return tqc.count_ops().get("cx", 0), tqc.depth()


def sampled_energies(theta, seed=5):
    """The energy of the UCCD circuit (compact encoding, four levels) as a
    device would return it: finite shots, then noise models built from the
    calibration data of two IBM processors.  Returns rows (label, E, error)."""
    from qiskit.primitives import BackendEstimatorV2
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime import EstimatorV2 as RuntimeEstimator
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2, FakeTorino
    H = hamiltonian_compact(4)
    qc = compiled(ansatz_circuit(4, 2), 3).assign_parameters(theta)
    rows = []
    for shots in (1000, 20000):
        # BackendEstimatorV2 samples: ceil(1/precision^2) shots for every group of
        # qubit-wise commuting strings.  (The EstimatorV2 of qiskit-aer instead adds
        # Gaussian noise of the requested precision to the exact expectation value.)
        est = BackendEstimatorV2(backend=AerSimulator(), options={"default_precision": 1 / np.sqrt(shots),
                                                                  "seed_simulator": seed})
        pub = est.run([(qc, H)]).result()[0]
        rows.append((f"Aer, {shots} shots per group of strings, no noise", float(pub.data.evs), float(pub.data.stds)))

    # a five-qubit device (retired; superconducting qubits on a line), through the
    # primitives of qiskit-ibm-runtime exactly as for a real backend
    backend = FakeManilaV2()
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=1)
    isa = pm.run(qc)                                   # native gates and connectivity of the device
    isa_H = H.apply_layout(isa.layout)                 # the observable on the physical qubits chosen
    n2 = sum(v for k, v in isa.count_ops().items() if k in ("cx", "cz", "ecr"))
    for level, label in ((0, "no mitigation"), (1, "readout mitigation")):
        est = RuntimeEstimator(mode=backend, options={"default_shots": 20000, "resilience_level": level,
                                                      "simulator": {"seed_simulator": seed}})
        pub = est.run([(isa, isa_H)]).result()[0]
        rows.append((f"{backend.name} noise model ({n2} CNOT), {label}", float(pub.data.evs), float(pub.data.stds)))

    # a 133-qubit Heron processor: only the four qubits in use are simulated
    backend = FakeTorino()
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3, seed_transpiler=1)
    isa = pm.run(qc)
    n2 = sum(v for k, v in isa.count_ops().items() if k in ("cx", "cz", "ecr"))
    est = BackendEstimatorV2(backend=AerSimulator.from_backend(backend, seed_simulator=seed),
                             options={"default_precision": 1 / np.sqrt(20000), "seed_simulator": seed})
    pub = est.run([(isa, H.apply_layout(isa.layout))]).result()[0]
    rows.append((f"{backend.name} noise model ({n2} CZ), no mitigation", float(pub.data.evs), float(pub.data.stds)))
    return rows


if __name__ == "__main__":
    if not HAVE_QISKIT:
        sys.exit("Qiskit is not installed: pip install qiskit qiskit-aer qiskit-ibm-runtime scipy")
    warnings.filterwarnings("ignore")
    np.set_printoptions(precision=6, suppress=True, linewidth=120)

    print("=== The Hamiltonians written as SparsePauliOp agree with the notes' Pauli sums")
    for L in (2, 4):
        for name, mine, book in (("compact", hamiltonian_compact(L), pairing_compact(L)),
                                 ("orbital", hamiltonian_orbital(L), pairing_orbital(L))):
            assert (mine - to_qiskit(book)).simplify(atol=1e-12).coeffs.__abs__().max() < 1e-12
            print(f"L = {L}, {name}: {mine.num_qubits} qubits, {len(mine) - 1} strings besides the identity")
    print(hamiltonian_compact(2))

    print("\n=== One pair on two levels")
    qc = ansatz_circuit(2, 1)
    print(compiled(qc, 3).draw("text"))
    E, theta, n_eval, overlap = vqe_pairing(2, 1)
    print(f"E = {E:.6f}  (exact {E_PAIRING_L2:.6f}), theta = {theta[0]:.4f}, {n_eval} energy evaluations")
    assert abs(E - E_PAIRING_L2) < 1e-9

    print("\n=== Two pairs on four levels, g = 1")
    print(f"{'encoding':>8} {'qubits':>6} {'ansatz':>22} {'param.':>6} {'E_VQE':>12} {'error':>9} {'overlap':>9} {'eval.':>6}")
    results = {}
    for encoding, qubits in (("compact", 4), ("orbital", 8)):
        for ansatz, name in (("uccd", "4 pair excitations"), ("all", "6 pair transfers")):
            E, theta, n_eval, overlap = vqe_pairing(4, 2, 1.0, encoding, ansatz)
            exact = sector_ground(pairing_compact(4), 2)[0]
            results[encoding, ansatz] = (E, theta)
            print(f"{encoding:>8} {qubits:6d} {name:>22} {len(theta):6d} {E:12.8f} {abs(E - exact):9.1e} {overlap:9.6f} {n_eval:6d}")
    assert abs(results["compact", "uccd"][0] - E_UCCD_L4) < 1e-8 and abs(results["orbital", "uccd"][0] - E_UCCD_L4) < 1e-8
    assert abs(results["compact", "all"][0] - exact) < 1e-8 and abs(results["orbital", "all"][0] - exact) < 1e-8
    print("UCCD angles:", results["compact", "uccd"][1])

    print("\n=== CNOT counts after transpilation to {cx, rz, sx, x}, all-to-all connectivity")
    print(f"{'encoding':>8} {'ansatz':>22} {'level 0':>8} {'level 3':>8} {'depth (level 3)':>16}")
    for encoding in ("compact", "orbital"):
        for ansatz, name in (("uccd", "4 pair excitations"), ("all", "6 pair transfers")):
            c0, _ = cnot_count(4, 2, encoding, ansatz, 0)
            c3, d3 = cnot_count(4, 2, encoding, ansatz, 3)
            print(f"{encoding:>8} {name:>22} {c0:8d} {c3:8d} {d3:16d}")

    print("\n=== Against the pairing strength g (compact encoding)")
    print(f"{'g':>5} {'exact':>11} {'UCCD':>11} {'six transfers':>14}")
    for g in G_VALUES:
        x = sector_ground(pairing_compact(4, g), 2)[0]
        E4 = vqe_pairing(4, 2, g, "compact", "uccd")[0]
        E6 = vqe_pairing(4, 2, g, "compact", "all")[0]
        print(f"{g:5.2f} {x:11.6f} {E4:11.6f} {E6:14.6f}")
        assert E4 >= x - 1e-9 and abs(E6 - x) < 1e-8

    print("\n=== The optimized UCCD circuit (compact encoding) with shots and with device noise")
    try:
        rows = sampled_energies(results["compact", "uccd"][1])
    except ImportError:
        sys.exit("qiskit-aer or qiskit-ibm-runtime is not installed; skipped")
    print(f"exact expectation value {results['compact', 'uccd'][0]:.5f}, reference determinant 1.00000, "
          f"exact ground state {exact:.5f}")
    for label, E, err in rows:
        print(f"{label:58s} {E:9.5f}" + (f" +- {err:.5f}" if err else ""))
