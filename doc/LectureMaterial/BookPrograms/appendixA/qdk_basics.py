"""Appendix A, Secs. A.3-A.5 with the Microsoft Quantum Development Kit
(tested with qdk 1.34): Q# operations in basics.qs, driven from Python.

The same three tasks as own_basics.py and qiskit_basics.py:

* gates: ``qsharp.dump_operation`` returns the unitary of a Q# operation;
  the matrices agree with common/gates.py without any reordering, since the
  QDK numbers the qubits of a register from the left, as the notes do;
* the Bell state: a Q# program run for 1000 shots with ``qsharp.run``, and its
  circuit drawn with ``qsharp.circuit``;
* VQE for the 2 x 2 and the 4 x 4 Hamiltonians: the ansatz is a Q# operation,
  the energy is computed from the simulator state (``DumpMachine``)
  and minimized with the notes' BFGS and parameter-shift gradients; then the
  energy at the minimum is estimated from shots, one Pauli string at a time,
  with the joint measurement ``Measure``.

Needs:  pip install qdk.   About three seconds.
"""
import os, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")     # no usage telemetry from the notes' programs

import numpy as np
import gates as G
from optimize import minimize
from tutorial_models import two_level, two_level_exact, two_qubit

try:
    import qdk
    from qdk import qsharp
    HAVE_QDK = True
except ImportError:                       # the notes' programs must run without the QDK
    HAVE_QDK = False

HERE = pathlib.Path(__file__).resolve().parent
LAMBDAS = np.linspace(0.0, 1.0, 11)
_loaded = False


def load():
    """Start the Q# interpreter (sparse state-vector simulator) and load basics.qs."""
    global _loaded
    if not _loaded:
        qsharp.init()
        qsharp.eval((HERE / "basics.qs").read_text())
        _loaded = True


def bits(shot):
    """A list of Q# Results as a bit string, qubit 0 first."""
    return "".join("1" if r == qsharp.Result.One else "0" for r in shot)


def bell_counts(shots=1000, seed=2026):
    load()
    counts = {}
    for shot in qsharp.run(qdk.code.BellPair, shots, seed=seed):
        counts[bits(shot)] = counts.get(bits(shot), 0) + 1
    return dict(sorted(counts.items()))


# ----------------------------------------------------------------------- VQE
def simulator_state(operation, *args):
    """Run a Q# operation that calls DumpMachine once and return the dumped
    amplitudes (qubit 0 = most significant bit, as in the notes).  Calling a
    compiled operation through qsharp.run costs tens of microseconds; passing
    source text to qsharp.eval in a loop is much slower, because every call
    compiles a new fragment."""
    shot = qsharp.run(operation, 1, *args, save_events=True)[0]
    return np.array(shot["dumps"][0].as_dense_state())


class Energy:
    """<psi(theta)|H|psi(theta)> with the state taken from the QDK simulator."""

    def __init__(self, H, operation):
        self.Hmat, self.operation, self.n_energy = H.matrix(), operation, 0

    def __call__(self, theta):
        self.n_energy += 1
        psi = simulator_state(self.operation, [float(t) for t in theta])
        return float(np.real(np.vdot(psi, self.Hmat @ psi)))

    def gradient(self, theta):
        """Two-term parameter-shift rule for rotation angles."""
        g = np.zeros(len(theta))
        for k in range(len(theta)):
            e = np.zeros(len(theta)); e[k] = np.pi / 2
            g[k] = 0.5 * (self(theta + e) - self(theta - e))
        return g


def run_vqe(H, operation, n_params, restarts=4, seed=1):
    rng = np.random.default_rng(seed)
    energy = Energy(H, operation)
    best = None
    for _ in range(restarts):
        theta, E, _ = minimize(energy, rng.uniform(-np.pi, np.pi, n_params), grad=energy.gradient)
        if best is None or E < best[0]:
            best = (E, theta)
    return best[0], best[1], energy.n_energy


def vqe_two_level(lam=1.0, **kw):
    load()
    return run_vqe(two_level(lam), qdk.code.DumpOneQubitAnsatz, 1, **kw)


def vqe_two_qubit(lam=1.0, **kw):
    load()
    return run_vqe(two_qubit(lam), qdk.code.DumpTwoQubitAnsatz, 4, **kw)


def energy_from_shots(H, theta, shots, seed=11):
    """Estimate <H> one Pauli string at a time: `shots` runs of the Q#
    program MeasureTwoQubitTerm per string.  Returns (energy, standard error)."""
    load()
    pauli = {"I": qsharp.Pauli.I, "X": qsharp.Pauli.X, "Y": qsharp.Pauli.Y, "Z": qsharp.Pauli.Z}
    E, var = 0.0, 0.0
    for k, (label, c) in enumerate(H.terms.items()):
        if set(label) == {"I"}:
            E += np.real(c)
            continue
        runs = qsharp.run(qdk.code.MeasureTwoQubitTerm, shots, [float(t) for t in theta],
                          [pauli[ch] for ch in label], seed=seed + 1000 * k)
        mean = np.mean([1.0 if r == qsharp.Result.Zero else -1.0 for r in runs])
        E += np.real(c) * mean
        var += np.real(c) ** 2 * (1 - mean ** 2) / shots
    return float(E), float(np.sqrt(var))


if __name__ == "__main__":
    if not HAVE_QDK:
        sys.exit("The QDK is not installed: pip install qdk")
    from importlib.metadata import version
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    print("qdk", version("qdk"))
    load()

    # ============================================================ gates
    print("\n=== Gates: qsharp.dump_operation against the matrices of common/gates.py")
    one = [("X(q[0])", G.X), ("Y(q[0])", G.Y), ("Z(q[0])", G.Z), ("H(q[0])", G.H), ("S(q[0])", G.S), ("T(q[0])", G.T),
           ("Rx(PI() / 2.0, q[0])", G.Rx(np.pi / 2)), ("Ry(PI() / 2.0, q[0])", G.Ry(np.pi / 2)),
           ("Rz(PI() / 2.0, q[0])", G.Rz(np.pi / 2))]
    two = [("CNOT(q[0], q[1])", G.CNOT), ("CZ(q[0], q[1])", G.CZ), ("SWAP(q[0], q[1])", G.SWAP)]
    for (body, U), n in [(g, 1) for g in one] + [(g, 2) for g in two]:
        M = np.array(qsharp.dump_operation(f"q => {body}", n))      # a Q# lambda expression
        assert np.allclose(M, U, atol=1e-6), body
    print("X Y Z H S T Rx Ry Rz CNOT CZ SWAP: identical matrices, no reordering of the qubits")
    print("CNOT(q[0], q[1]):")
    print(np.array(qsharp.dump_operation("q => CNOT(q[0], q[1])", 2)).real.astype(int))
    # a controlled gate generated by the compiler: Controlled H = the functor applied to H
    CH = np.array(qsharp.dump_operation("q => Controlled H([q[0]], q[1])", 2))
    assert np.allclose(CH, G.controlled(G.H), atol=1e-6)
    print("Controlled H([q[0]], q[1]) equals controlled(H) of common/gates.py")

    # ============================================================ Bell state
    print("\n=== The Bell state |Phi+>")
    print(qsharp.circuit(operation="PrepareBell"))
    print("unitary of PrepareBell, first column = the Bell state:",
          np.array(qsharp.dump_operation("PrepareBell", 2))[:, 0].real)
    counts = bell_counts(1000)
    print("1000 shots of BellPair():", counts)
    xcounts = {}
    for shot in qsharp.run(qdk.code.BellPairXBasis, 1000, seed=2026):
        xcounts[bits(shot)] = xcounts.get(bits(shot), 0) + 1
    print("1000 shots of BellPairXBasis():", dict(sorted(xcounts.items())))
    assert set(counts) == {"00", "11"} and set(xcounts) == {"00", "11"}

    # ============================================================ VQE
    print("\n=== VQE with the Q# ansatz, energies from the simulator state, BFGS with parameter-shift gradients")
    print(f"{'lambda':>6} {'2x2 exact':>11} {'2x2 VQE':>11} {'error':>9} {'4x4 exact':>11} {'4x4 VQE':>11} {'error':>9} {'evaluations':>12}")
    for lam in LAMBDAS:
        E1, _, n1 = vqe_two_level(lam)
        E2, theta2, n2 = vqe_two_qubit(lam)
        x1, x2 = two_level_exact(lam), np.linalg.eigvalsh(two_qubit(lam).matrix())[0]
        print(f"{lam:6.1f} {x1:11.6f} {E1:11.6f} {abs(E1 - x1):9.1e} {x2:11.6f} {E2:11.6f} {abs(E2 - x2):9.1e} {n1:5d} + {n2:4d}")
        assert abs(E1 - x1) < 1e-8 and abs(E2 - x2) < 1e-8

    print("\n=== The 4 x 4 energy at lambda = 1 from shots at the optimal angles, Measure(paulis, qs)")
    H = two_qubit(1.0)
    for shots in (100, 1000, 10000):
        E, err = energy_from_shots(H, theta2, shots)
        print(f"{shots:6d} shots per string: E = {E:8.4f} +- {err:.4f}   (exact {x2:.4f})")
        assert abs(E - x2) < 5 * err
