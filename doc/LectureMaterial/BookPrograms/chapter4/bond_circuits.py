"""Chapter 4, Sec. 4.6: the product formulas of the two spin chains as circuits.

* exp(-i theta Z_i Z_j) with two CNOT gates (Eq. 4.zzgate) and the general
  two-qubit exponential exp(-i(a XX + b YY + c ZZ)) with three (Eq. 4.xyzgate,
  Fig. 4.bond), both checked against the matrix exponential;
* the Heisenberg bond as a partial SWAP, Eq. (4.partialswap);
* one second-order step of the Ising and of the Heisenberg chain as a
  ``Circuit``, compared with the matrix of ``ProductFormula``;
* gates, CNOT gates and depth of a step for chains of 4, 8 and 16 sites
  (Table 4.gates), and the CNOT count of the quenches of Table 4.quench.

About five seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from circuit import Circuit
from pauli_circuits import pauli_rotation, gate_counts
from product_formulas import ProductFormula, ising_terms, heisenberg_terms, formula_sequence, merge


def zz_rotation(circ, i, j, theta):
    """exp(-i theta Z_i Z_j): CNOT, R_z(2 theta) on the target, CNOT (Eq. 4.zzgate)."""
    circ.cnot(i, j); circ.rz(2 * theta, j); circ.cnot(i, j)
    return circ


def xyz_rotation(circ, i, j, a, b, c):
    """exp(-i(a X_iX_j + b Y_iY_j + c Z_iZ_j)) with three CNOT gates, up to the
    global phase exp(i pi/4) (Eq. 4.xyzgate; the circuit of Vatan and Williams)."""
    circ.rz(-np.pi / 2, j)
    circ.cnot(j, i)
    circ.rz(2 * c + np.pi / 2, i)
    circ.ry(-2 * a - np.pi / 2, j)
    circ.cnot(i, j)
    circ.ry(2 * b + np.pi / 2, j)
    circ.cnot(j, i)
    circ.rz(np.pi / 2, i)
    return circ


def chain_bonds(n):
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n - 1, 2)]
    return even, odd


def ising_circuit(n, J, h, dt, steps=1, order=2):
    """`steps` steps of the Ising chain: ZZ layers and R_x layers in the order
    of the product formula, neighboring layers of the same kind merged."""
    seq = merge(formula_sequence(2, order) * steps)
    even, odd = chain_bonds(n)
    circ = Circuit(n)
    for j, c in seq:
        if j == 0:                                  # exp(-i c dt H_ZZ), H_ZZ = -J sum ZZ
            for a, b in even + odd:
                zz_rotation(circ, a, b, -J * c * dt)
        else:                                       # exp(-i c dt H_X) = prod R_x(-2 h c dt)
            for q in range(n):
                circ.rx(-2 * h * c * dt, q)
    return circ


def heisenberg_circuit(n, J, dt, steps=1, order=2, optimized=True):
    """`steps` steps of the Heisenberg chain in the even/odd splitting.  With
    optimized=True a bond is the three-CNOT gate, otherwise three Pauli
    rotations of two CNOT gates each."""
    seq = merge(formula_sequence(2, order) * steps)
    layers = chain_bonds(n)
    circ = Circuit(n)
    for j, c in seq:
        theta = J * c * dt / 4
        for a, b in layers[j]:
            if optimized:
                xyz_rotation(circ, a, b, theta, theta, theta)
            else:
                for P in "XYZ":
                    label = "".join(P if q in (a, b) else "I" for q in range(n))
                    pauli_rotation(circ, label, theta)
    return circ


def same_up_to_phase(U, V):
    k = np.argmax(np.abs(V))
    phase = U.flat[k] / V.flat[k]
    return bool(abs(abs(phase) - 1) < 1e-9 and np.allclose(U, phase * V, atol=1e-9)), phase


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    XX, YY, ZZ = (np.kron(P, P) for P in (G.X, G.Y, G.Z))

    def expi(Hm):
        w, V = np.linalg.eigh(Hm)
        return (V * np.exp(-1j * w)) @ V.conj().T

    # ----------------------------------------------------------- two-qubit gates
    print("=== Two-qubit exponentials")
    theta = 0.37
    ok, ph = same_up_to_phase(zz_rotation(Circuit(2), 0, 1, theta).unitary(), expi(theta * ZZ))
    print(f"exp(-i theta ZZ) with 2 CNOTs: {ok}, phase {ph:.6f}")
    assert ok and abs(ph - 1) < 1e-12
    rng = np.random.default_rng(4)
    for a, b, c in [(0.31, 0.47, 0.83)] + [tuple(rng.uniform(-np.pi, np.pi, 3)) for _ in range(20)]:
        ok, ph = same_up_to_phase(xyz_rotation(Circuit(2), 0, 1, a, b, c).unitary(), expi(a * XX + b * YY + c * ZZ))
        assert ok and abs(ph - np.exp(-1j * np.pi / 4)) < 1e-9
    circ = xyz_rotation(Circuit(2), 0, 1, 0.31, 0.47, 0.83)
    print(f"exp(-i(a XX + b YY + c ZZ)) with 3 CNOTs: 21 angle triples verified, circuit = exp(-i pi/4) x exponential; "
          f"gates, CNOTs, depth = {gate_counts(circ)}")
    naive = Circuit(2)
    for P, ang in zip("XYZ", (0.31, 0.47, 0.83)):
        pauli_rotation(naive, P + P, ang)
    ok, ph = same_up_to_phase(naive.unitary(), expi(0.31 * XX + 0.47 * YY + 0.83 * ZZ))
    assert ok
    print(f"the same from three Pauli rotations: gates, CNOTs, depth = {gate_counts(naive)}")
    # the Heisenberg bond is a partial SWAP
    lhs = expi(theta * (XX + YY + ZZ))
    rhs = np.exp(1j * theta) * (np.cos(2 * theta) * np.eye(4) - 1j * np.sin(2 * theta) * G.SWAP)
    assert np.allclose(XX + YY + ZZ, 2 * G.SWAP - np.eye(4)) and np.allclose(lhs, rhs)
    print("XX + YY + ZZ = 2 SWAP - 1 and exp(-i theta(XX+YY+ZZ)) = e^{i theta}(cos 2theta - i sin 2theta SWAP): True")
    print(f"at theta = pi/4 the bond is the SWAP gate up to a phase: {same_up_to_phase(expi(np.pi / 4 * (XX + YY + ZZ)), G.SWAP)[0]}")

    # --------------------------------------------- steps as circuits vs matrices
    print("\n=== One second-order step as a circuit against the matrix of ProductFormula (n = 6)")
    n, dt = 6, 0.2
    U = ising_circuit(n, 1.0, 1.0, dt).unitary()
    S = ProductFormula(ising_terms(n, 1.0, 1.0), 2).step(dt)
    ok, ph = same_up_to_phase(U, S)
    print(f"Ising chain: equal up to a phase {ok}")
    assert ok
    S = ProductFormula(heisenberg_terms(n, 1.0, "evenodd"), 2).step(dt)
    for opt in (True, False):
        ok, ph = same_up_to_phase(heisenberg_circuit(n, 1.0, dt, optimized=opt).unitary(), S)
        print(f"Heisenberg chain, {'three-CNOT bonds' if opt else 'Pauli rotations'}: equal up to a phase {ok}")
        assert ok

    # ------------------------------------------------------------- gate counts
    print("\n=== Gates of second-order steps (Table 4.gates): gates, CNOTs, depth")
    print(f"{'chain':>34s} {'n':>3s} {'one step':>18s} {'per step in a long run':>24s}")
    table = {}
    for name, build in (("Ising", lambda n, s: ising_circuit(n, 1.0, 1.0, 0.1, s)),
                        ("Heisenberg, three-CNOT bonds", lambda n, s: heisenberg_circuit(n, 1.0, 0.1, s)),
                        ("Heisenberg, Pauli rotations", lambda n, s: heisenberg_circuit(n, 1.0, 0.1, s, optimized=False))):
        for n in (4, 8, 16):
            one = gate_counts(build(n, 1))
            c10, c11 = gate_counts(build(n, 10)), gate_counts(build(n, 11))
            per = tuple(b - a for a, b in zip(c10, c11))
            table[(name, n)] = (one, per)
            print(f"{name:>34s} {n:3d} {str(one):>18s} {str(per):>24s}")

    # --------------------------------------------- the quenches of Table 4.quench
    print("\n=== CNOT gates of the quenches of lattice_dynamics.py (n = 8)")
    for order, dt, T in ((2, 0.25, 5.0), (4, 0.25, 5.0), (2, 0.015625, 5.0)):
        c = gate_counts(ising_circuit(8, 1.0, 1.0, dt, int(round(T / dt)), order))
        print(f"Ising, order {order}, dt = {dt:<8g}: {c[0]:6d} gates, {c[1]:6d} CNOTs, depth {c[2]}")
    for dt in (0.4, 0.1):
        c = gate_counts(heisenberg_circuit(8, 1.0, dt, int(round(6.0 / dt)), 2))
        print(f"Heisenberg, order 2, dt = {dt:<5g}: {c[0]:6d} gates, {c[1]:6d} CNOTs, depth {c[2]}")
