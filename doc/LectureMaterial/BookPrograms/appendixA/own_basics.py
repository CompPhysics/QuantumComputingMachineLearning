"""Appendix A, Secs. A.3-A.5 with the notes' own simulator (NumPy only).

* one- and two-qubit gates as matrices and their action on basis states
  (Table A.gates), with the identities H Z H = X, S^2 = Z, T^2 = S and
  CNOT = (I x H) CZ (I x H);
* the Bell state |Phi+>: circuit, state vector, 1000 shots, and the
  correlations <ZZ> = <XX> = 1, <YY> = -1 (Table A.bell);
* VQE for the 2 x 2 Hamiltonian of Sec. 2.9 with one R_y rotation and for the
  4 x 4 Hamiltonian of Eq. (A.twoqubit) with four R_y rotations and one CNOT,
  as functions of the coupling lambda, with parameter-shift gradients, and
  once with a finite number of shots (Table A.smallvqe, Fig. A.smallvqe).

The functions ``bell_counts``, ``vqe_two_level`` and ``vqe_two_qubit`` have
counterparts of the same name in qiskit_basics.py and qdk_basics.py.
Two seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from circuit import Circuit
from statevector import StateVector
from pauli import PauliSum
from vqe import VQE, Ansatz
from tutorial_models import two_level, two_level_exact, two_qubit

LAMBDAS = np.linspace(0.0, 1.0, 11)


# ------------------------------------------------------------------ circuits
def bell_circuit():
    """H on qubit 0, then CNOT with qubit 0 as control: |00> -> (|00> + |11>)/sqrt(2)."""
    return Circuit(2).h(0).cnot(0, 1)


def bell_counts(shots=1000, seed=2026):
    """Counts of the four bit strings from `shots` measurements of |Phi+>."""
    return bell_circuit().run().sample(shots, np.random.default_rng(seed))


def one_qubit_circuit(theta):
    """R_y(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>."""
    return Circuit(1).ry(theta[0], 0)


def two_qubit_circuit(theta):
    """R_y on both qubits, one CNOT, R_y on both qubits: four parameters."""
    return Circuit(2).ry(theta[0], 0).ry(theta[1], 1).cnot(0, 1).ry(theta[2], 0).ry(theta[3], 1)


class CircuitAnsatz(Ansatz):
    """An ansatz given by a function theta -> Circuit whose parameters are
    angles of R_x, R_y or R_z gates, each used once (two-term shift rule)."""

    def __init__(self, n, n_params, build):
        self.n, self.n_params, self.build = n, n_params, build

    def state(self, theta):
        return self.build(self.parameters(theta)).run().psi


# ----------------------------------------------------------------------- VQE
def run_vqe(H, ansatz, restarts=4, seed=1, shots=None):
    """Best of `restarts` BFGS minimizations with parameter-shift gradients.
    Returns (energy, parameters, number of energy evaluations of all restarts)."""
    rng = np.random.default_rng(seed)
    best, n_energy = None, 0
    for _ in range(restarts):
        vqe = VQE(H, ansatz, shots=shots, rng=rng)
        theta0 = ansatz.random_parameters(rng)
        theta, E = vqe.bfgs(theta0) if shots is None else vqe.spsa(theta0, iters=200)
        n_energy += vqe.n_energy
        if best is None or E < best[0]:
            best = (E, theta)
    return best[0], best[1], n_energy


def vqe_two_level(lam=1.0, **kw):
    return run_vqe(two_level(lam), CircuitAnsatz(1, 1, one_qubit_circuit), **kw)


def vqe_two_qubit(lam=1.0, **kw):
    return run_vqe(two_qubit(lam), CircuitAnsatz(2, 4, two_qubit_circuit), **kw)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=120)

    # ============================================================ gates
    print("=== One-qubit gates: matrices and their action on |0> and |1>")
    one = [("X", G.X), ("Y", G.Y), ("Z", G.Z), ("H", G.H), ("S", G.S), ("T", G.T),
           ("Rx(pi/2)", G.Rx(np.pi / 2)), ("Ry(pi/2)", G.Ry(np.pi / 2)), ("Rz(pi/2)", G.Rz(np.pi / 2))]
    for name, U in one:
        assert G.is_unitary(U)
        print(f"{name:9s} {np.array2string(U, separator=', ').replace(chr(10), '')}")
        print(f"{'':9s} |0> -> {StateVector(1).apply(U, 0)}    |1> -> {StateVector.from_bits('1').apply(U, 0)}")
    assert np.allclose(G.H @ G.Z @ G.H, G.X) and np.allclose(G.S @ G.S, G.Z) and np.allclose(G.T @ G.T, G.S)
    assert np.allclose(G.Rx(np.pi), -1j * G.X) and np.allclose(G.Ry(np.pi), -1j * G.Y)
    print("checked: H Z H = X, S^2 = Z, T^2 = S, Rx(pi) = -i X, Ry(pi) = -i Y")

    print("\n=== Two-qubit gates in the basis |00>, |01>, |10>, |11> (qubit 0 is the left bit)")
    for name, U in (("CNOT", G.CNOT), ("CZ", G.CZ), ("SWAP", G.SWAP)):
        print(f"{name}:\n{U.real.astype(int)}")
    IH = np.kron(G.I, G.H)
    assert np.allclose(IH @ G.CZ @ IH, G.CNOT)
    print("checked: CNOT = (I x H) CZ (I x H)")
    for bits in ("00", "01", "10", "11"):
        out = StateVector.from_bits(bits).cnot(0, 1)
        print(f"CNOT |{bits}> = {out}")

    # ============================================================ Bell state
    print("\n=== The Bell state |Phi+>")
    circ = bell_circuit()
    print(circ.draw())
    psi = circ.run()
    print("state:", psi)
    counts = bell_counts(1000)
    print("1000 shots:", counts)
    for label in ("ZZ", "XX", "YY", "ZI", "IZ"):
        print(f"<{label}> = {np.real(PauliSum({label: 1.0}).expectation(psi.psi)):+.4f}", end="   ")
    print()
    # measuring both qubits in the X basis: Hadamards before the measurement
    xbasis = circ.run().h(0).h(1).sample(1000, np.random.default_rng(2026))
    print("1000 shots after H on both qubits (X basis):", xbasis)
    assert set(counts) == {"00", "11"} and set(xbasis) == {"00", "11"}

    # ============================================================ VQE
    print("\n=== VQE for the 2 x 2 Hamiltonian H = a I + b Z + c X, ansatz R_y(theta)|0>")
    print(f"{'lambda':>6} {'exact':>11} {'VQE':>11} {'error':>9} {'theta':>8} {'evaluations':>12}")
    rows1 = []
    for lam in LAMBDAS:
        E, theta, n_eval = vqe_two_level(lam)
        exact = two_level_exact(lam)
        rows1.append((lam, exact, E))
        print(f"{lam:6.1f} {exact:11.6f} {E:11.6f} {abs(E - exact):9.1e} {np.mod(theta[0], 2 * np.pi):8.4f} {n_eval:12d}")
        assert abs(E - exact) < 1e-9
    # the minimum is known in closed form: tan(theta) = c/b on the branch with cos(theta) of sign -b
    H = two_level(1.0)
    b, c = H.terms["Z"], H.terms["X"]
    theta_exact = np.mod(np.arctan2(-c, -b), 2 * np.pi)
    print(f"lambda = 1: theta = atan2(-c, -b) = {theta_exact:.4f}, E = a - sqrt(b^2 + c^2) = {two_level_exact(1.0):.6f}")

    print("\n=== VQE for the 4 x 4 Hamiltonian, ansatz R_y R_y - CNOT - R_y R_y")
    print(f"{'lambda':>6} {'exact':>11} {'VQE':>11} {'error':>9} {'<ZZ>':>6} {'entropy':>8} {'evaluations':>12}")
    rows2 = []
    ansatz2 = CircuitAnsatz(2, 4, two_qubit_circuit)
    for lam in LAMBDAS:
        E, theta, n_eval = vqe_two_qubit(lam)
        Hm = two_qubit(lam).matrix()
        exact = np.linalg.eigvalsh(Hm)[0]
        psi = ansatz2.state(theta)
        zz = np.real(PauliSum({"ZZ": 1.0}).expectation(psi))
        p = np.linalg.svd(psi.reshape(2, 2), compute_uv=False) ** 2      # Schmidt coefficients
        entropy = abs(float(-sum(x * np.log2(x) for x in p if x > 1e-15)))
        rows2.append((lam, exact, E, entropy))
        print(f"{lam:6.1f} {exact:11.6f} {E:11.6f} {abs(E - exact):9.1e} {zz:+6.2f} {entropy:8.4f} {n_eval:12d}")
        assert abs(E - exact) < 1e-8
    # the two parity sectors cross: solve E_even(lambda) = E_odd(lambda) by bisection
    gap = lambda x: (3.5 + 3 * x - np.sqrt(12.25 + 4 * x * x)) - (4.5 - 3 * x - 2 * np.sqrt(1 + x * x))
    lo, hi = 0.3, 0.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    print(f"the even (ZZ = +1) and odd (ZZ = -1) sectors cross at lambda = {lo:.4f}")

    print("\n=== The same two minimizations at lambda = 1 with 1000 shots per measurement setting (SPSA)")
    for name, f, exact in (("2 x 2", vqe_two_level, two_level_exact(1.0)),
                           ("4 x 4", vqe_two_qubit, np.linalg.eigvalsh(two_qubit(1.0).matrix())[0])):
        E, theta, n_eval = f(1.0, shots=1000, restarts=1, seed=3)
        print(f"{name}: sampled energy at the end {E:.4f}, exact {exact:.4f}, {n_eval} energy evaluations")

    # ============================================================ figure
    from bookplot import savefig, plt
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    lam_fine = np.linspace(0, 1, 201)
    spec1 = np.array([np.linalg.eigvalsh(two_level(x).matrix()) for x in lam_fine])
    spec2 = np.array([np.linalg.eigvalsh(two_qubit(x).matrix()) for x in lam_fine])
    for ax, spec, rows, title in ((axes[0], spec1, rows1, r"$2\times2$"), (axes[1], spec2, rows2, r"$4\times4$")):
        ax.plot(lam_fine, spec, color="0.6", lw=1)
        ax.plot([r[0] for r in rows], [r[2] for r in rows], "o", color="C3", ms=5, label="VQE")
        ax.set_xlabel(r"$\lambda$"); ax.set_ylabel("energy"); ax.set_title(title, fontsize=10)
        ax.legend(frameon=False)
    path = savefig(fig, "appendixA", "smallvqe")
    print("\nfigure written to", path.relative_to(path.parents[2]))
