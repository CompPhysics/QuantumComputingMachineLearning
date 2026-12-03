"""Appendix A, Secs. A.3-A.5 with Qiskit (tested with qiskit 2.6 and qiskit-aer 0.18).

The same three tasks as own_basics.py:

* gates as ``Operator``s of small ``QuantumCircuit``s.  Qiskit numbers the
  qubits from the right (qubit 0 is the least significant bit), the notes from
  the left; ``Operator.reverse_qargs()`` converts, and the matrices then agree
  with common/gates.py;
* the Bell state: ``Statevector``, a text drawing, and 1000 shots with the
  ``StatevectorSampler`` primitive;
* VQE for the 2 x 2 and the 4 x 4 Hamiltonians: ``SparsePauliOp`` for the
  Hamiltonian, a parametrized circuit, the ``StatevectorEstimator`` primitive
  for the energy and SciPy's BFGS with parameter-shift gradients, then one
  minimization with 1000 shots per group of Pauli strings (Aer simulator,
  ``BackendEstimatorV2``, COBYLA).

Needs:  pip install qiskit qiskit-aer scipy.   About five seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from tutorial_models import two_level, two_level_exact, two_qubit

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import Operator, Statevector, SparsePauliOp
    from qiskit.primitives import StatevectorSampler, StatevectorEstimator
    from scipy.optimize import minimize
    HAVE_QISKIT = True
except ImportError:                       # the notes' programs must run without Qiskit
    HAVE_QISKIT = False

LAMBDAS = np.linspace(0.0, 1.0, 11)


# ------------------------------------------------------------- conventions
def to_qiskit(H):
    """A PauliSum of the notes as a SparsePauliOp.  ``from_sparse_list`` takes
    (letters, qubit indices, coefficient), which avoids the question of which
    end of a label is qubit 0."""
    terms = []
    for label, c in H.terms.items():
        qubits = [q for q, ch in enumerate(label) if ch != "I"]
        terms.append(("".join(label[q] for q in qubits), qubits, c))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=H.n)


def book_order(x):
    """Reverse the qubit order of an Operator or a Statevector: Qiskit's
    little-endian index -> the notes' index with qubit 0 as the leftmost bit."""
    return np.asarray(x.reverse_qargs().data)


# ------------------------------------------------------------------ circuits
def bell_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)                 # control 0, target 1
    return qc


def bell_counts(shots=1000, seed=2026):
    qc = bell_circuit()
    qc.measure_all()            # adds a classical register called "meas"
    result = StatevectorSampler(seed=seed).run([qc], shots=shots).result()
    return dict(sorted(result[0].data.meas.get_counts().items()))


def one_qubit_circuit():
    theta = ParameterVector("theta", 1)
    qc = QuantumCircuit(1)
    qc.ry(theta[0], 0)
    return qc


def two_qubit_circuit():
    theta = ParameterVector("theta", 4)
    qc = QuantumCircuit(2)
    qc.ry(theta[0], 0); qc.ry(theta[1], 1)
    qc.cx(0, 1)
    qc.ry(theta[2], 0); qc.ry(theta[3], 1)
    return qc


# ----------------------------------------------------------------------- VQE
class Energy:
    """E(theta) = <psi(theta)|H|psi(theta)> from an Estimator primitive, and
    its parameter-shift gradient for circuits whose parameters are rotation
    angles: all 2n shifted circuits are sent as one batched job."""

    def __init__(self, circuit, hamiltonian, estimator=None):
        self.circuit, self.H = circuit, hamiltonian
        self.estimator = StatevectorEstimator() if estimator is None else estimator
        self.n_energy = 0

    def __call__(self, theta):
        self.n_energy += 1
        pub = (self.circuit, self.H, np.asarray(theta, dtype=float))
        return float(self.estimator.run([pub]).result()[0].data.evs)

    def gradient(self, theta):
        theta = np.asarray(theta, dtype=float)
        n = len(theta)
        shifts = np.vstack([theta + np.pi / 2 * np.eye(n), theta - np.pi / 2 * np.eye(n)])
        self.n_energy += 2 * n
        evs = self.estimator.run([(self.circuit, self.H, shifts)]).result()[0].data.evs
        return 0.5 * (evs[:n] - evs[n:])


def run_vqe(H, circuit, restarts=4, seed=1):
    """Best of `restarts` BFGS runs; returns (energy, parameters, energy evaluations)."""
    rng = np.random.default_rng(seed)
    energy = Energy(circuit, to_qiskit(H))
    best = None
    for _ in range(restarts):
        theta0 = rng.uniform(-np.pi, np.pi, circuit.num_parameters)
        res = minimize(energy, theta0, jac=energy.gradient, method="BFGS", options={"gtol": 1e-8})
        if best is None or res.fun < best[0]:
            best = (float(res.fun), res.x)
    return best[0], best[1], energy.n_energy


def vqe_two_level(lam=1.0, **kw):
    return run_vqe(two_level(lam), one_qubit_circuit(), **kw)


def vqe_two_qubit(lam=1.0, **kw):
    return run_vqe(two_qubit(lam), two_qubit_circuit(), **kw)


if __name__ == "__main__":
    if not HAVE_QISKIT:
        sys.exit("Qiskit is not installed: pip install qiskit qiskit-aer scipy")
    import qiskit
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    print("qiskit", qiskit.__version__)

    # ============================================================ gates
    print("\n=== One-qubit gates: Operator(circuit) against the matrices of common/gates.py")
    one = [("x", (), G.X), ("y", (), G.Y), ("z", (), G.Z), ("h", (), G.H), ("s", (), G.S), ("t", (), G.T),
           ("rx", (np.pi / 2,), G.Rx(np.pi / 2)), ("ry", (np.pi / 2,), G.Ry(np.pi / 2)),
           ("rz", (np.pi / 2,), G.Rz(np.pi / 2))]
    for name, args, U in one:
        qc = QuantumCircuit(1)
        getattr(qc, name)(*args, 0)                  # qc.x(0), qc.rx(pi/2, 0), ...
        assert np.allclose(Operator(qc).data, U)
    print("x y z h s t rx ry rz: identical matrices (same conventions for the rotations)")

    print("\n=== Two-qubit gates and the order of the qubits")
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    print("Operator of cx(0, 1) as Qiskit prints it (basis |q1 q0>):")
    print(Operator(qc).data.real.astype(int))
    print("after reverse_qargs() (basis |q0 q1>, the notes' CNOT):")
    print(book_order(Operator(qc)).real.astype(int))
    for name, U in (("cx", G.CNOT), ("cz", G.CZ), ("swap", G.SWAP)):
        qc = QuantumCircuit(2)
        getattr(qc, name)(0, 1)
        assert np.allclose(book_order(Operator(qc)), U)
    print("cx cz swap: identical to common/gates.py after reverse_qargs()")
    qc = QuantumCircuit(2)
    qc.x(0)
    print("x(0) on |00> gives the label", list(Statevector(qc).probabilities_dict())[0], "(qubit 0 is the right bit)")

    # ============================================================ Bell state
    print("\n=== The Bell state |Phi+>")
    bell = bell_circuit()
    print(bell.draw("text"))
    print("amplitudes:", np.asarray(Statevector(bell).data))
    counts = bell_counts(1000)
    print("1000 shots:", counts)
    psi = Statevector(bell)
    for label in ("ZZ", "XX", "YY"):
        print(f"<{label}> = {psi.expectation_value(SparsePauliOp(label)).real:+.4f}", end="   ")
    print()
    assert set(counts) == {"00", "11"}

    # ============================================================ VQE
    print("\n=== The Hamiltonians as SparsePauliOp")
    print(to_qiskit(two_level(1.0)))
    print(to_qiskit(two_qubit(1.0)))
    assert np.allclose(book_order(Operator(to_qiskit(two_qubit(1.0)))), two_qubit(1.0).matrix())
    print(two_qubit_circuit().draw("text"))

    print("\n=== VQE, exact expectation values (StatevectorEstimator), BFGS with parameter-shift gradients")
    print(f"{'lambda':>6} {'2x2 exact':>11} {'2x2 VQE':>11} {'error':>9} {'4x4 exact':>11} {'4x4 VQE':>11} {'error':>9} {'evaluations':>12}")
    for lam in LAMBDAS:
        E1, _, n1 = vqe_two_level(lam)
        E2, _, n2 = vqe_two_qubit(lam)
        x1, x2 = two_level_exact(lam), np.linalg.eigvalsh(two_qubit(lam).matrix())[0]
        print(f"{lam:6.1f} {x1:11.6f} {E1:11.6f} {abs(E1 - x1):9.1e} {x2:11.6f} {E2:11.6f} {abs(E2 - x2):9.1e} {n1:5d} + {n2:4d}")
        assert abs(E1 - x1) < 1e-8 and abs(E2 - x2) < 1e-8

    print("\n=== The 4 x 4 problem at lambda = 1 with 1000 shots per group of strings (Aer simulator, COBYLA)")
    try:
        from qiskit_aer import AerSimulator
        from qiskit.primitives import BackendEstimatorV2
    except ImportError:
        sys.exit("qiskit-aer is not installed; skipped")
    circuit, H = two_qubit_circuit(), to_qiskit(two_qubit(1.0))
    calls = [0]

    def sampled_energy(theta):
        """A fresh seed for every call: independent shot noise, as on a device.
        BackendEstimatorV2 takes ceil(1/precision^2) shots per group of strings."""
        calls[0] += 1
        est = BackendEstimatorV2(backend=AerSimulator(), options={"default_precision": 1 / np.sqrt(1000),
                                                                  "seed_simulator": 100 + calls[0]})
        return float(est.run([(circuit, H, theta)]).result()[0].data.evs)

    res = minimize(sampled_energy, np.random.default_rng(3).uniform(-np.pi, np.pi, 4), method="COBYLA",
                   options={"rhobeg": 0.5, "maxiter": 200})
    exact_at_theta = Energy(circuit, H)(res.x)
    print(f"sampled energy at the end {res.fun:.4f}; exact expectation at the same angles {exact_at_theta:.4f}; "
          f"ground state {np.linalg.eigvalsh(two_qubit(1.0).matrix())[0]:.4f}; {calls[0]} evaluations")
    repeat = [sampled_energy(res.x) for _ in range(20)]
    print(f"twenty repetitions at the final angles: mean {np.mean(repeat):.4f}, standard deviation {np.std(repeat, ddof=1):.4f}")
