"""Appendix A: the Hamiltonians of the tutorial examples, in the notes' conventions.

Every program of this folder -- the ones written with the notes' own
simulator, with Qiskit and with the QDK -- takes its Hamiltonians and its
reference numbers from here, so that the three implementations are compared
on identical input.

* ``two_level(lam)``: the 2 x 2 matrix of Sec. 2.9, H = H_0 + lam H_I, as
  a I + b Z + c X (Eq. A.twolevel);
* ``two_qubit(lam)``: a 4 x 4 matrix, H_0 = diag(0, 2.5, 6.5, 7) in the basis
  |00>, |01>, |10>, |11> plus lam (H_x XX + H_z ZZ) (Eq. A.twoqubit);
* ``pairing_compact(L, g)``: the pairing model with one qubit per level,
  Eq. (3.jwpairingcompact);
* ``pairing_orbital(L, g)``: the same model with one qubit per spin-orbital
  (Jordan-Wigner, qubit 2p + spin), Eqs. (3.jwpairingdiag) and (3.jwtwobody);
* ``pair_generator``, ``orbital_pair_generator``: Hermitian generators G with
  exp(-i theta G) the pair excitation of Eq. (3.pairgadget), in either encoding.

Qubit 0 is the leftmost character of a Pauli label and the most significant
bit of a basis-state index, as everywhere in the notes.  Run as a script the
module prints the Pauli decompositions and the exact spectra.  One second.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from pauli import PauliSum
from models import PairingModel
from jordanwigner import JordanWigner
from mapped_models import compact_pairing

# parameters of the two small examples
E1, E2, V11, V22, V12 = 0.0, 4.0, 3.0, -3.0, 0.2          # Sec. 2.9
EPS = (0.0, 2.5, 6.5, 7.0)                                 # energies of |00>, |01>, |10>, |11>
HX, HZ = 2.0, 3.0


def two_level(lam=1.0):
    """H = a I + b Z + c X with a = E_+ + lam V_+, b = E_- + lam V_-, c = lam V_12."""
    a = (E1 + E2) / 2 + lam * (V11 + V22) / 2
    b = (E1 - E2) / 2 + lam * (V11 - V22) / 2
    return PauliSum({"I": a, "Z": b, "X": lam * V12}, 1)


def two_level_exact(lam=1.0):
    H = two_level(lam)
    a, b, c = (np.real(H.terms.get(k, 0.0)) for k in "IZX")
    return a - np.hypot(b, c)


def two_qubit(lam=1.0):
    """H = diag(EPS) + lam (HX XX + HZ ZZ): five Pauli strings."""
    e00, e01, e10, e11 = EPS
    return PauliSum({"II": (e00 + e01 + e10 + e11) / 4,
                     "ZI": (e00 + e01 - e10 - e11) / 4,
                     "IZ": (e00 - e01 + e10 - e11) / 4,
                     "ZZ": (e00 - e01 - e10 + e11) / 4 + lam * HZ,
                     "XX": lam * HX}, 2)


def pairing_compact(L=4, g=1.0, xi=1.0):
    """One qubit per level: |1> is a level holding a pair."""
    return compact_pairing(PairingModel(L, g=g, xi=xi))


def pairing_orbital(L=4, g=1.0, xi=1.0):
    """One qubit per spin-orbital: level p with spin s on qubit 2p + s."""
    pm = PairingModel(L, g=g, xi=xi)
    return JordanWigner(2 * L).map_hamiltonian(pm.h, pm.v)


def pair_generator(n, i, a):
    """Compact encoding: exp(-i theta G) = exp(theta (S+_a S-_i - h.c.))."""
    return (-0.5) * (PauliSum.single(n, i, "Y") * PauliSum.single(n, a, "X")
                     - PauliSum.single(n, i, "X") * PauliSum.single(n, a, "Y"))


def orbital_pair_generator(n, i, a):
    """Orbital encoding: exp(-i theta G) = exp(theta (A+_a A_i - h.c.)), with
    A+_p = a+_{p,up} a+_{p,down}; eight commuting strings of weight four."""
    jw = JordanWigner(n)
    up = lambda p: jw.create(2 * p) * jw.create(2 * p + 1)          # A+_p
    dn = lambda p: jw.annihilate(2 * p + 1) * jw.annihilate(2 * p)  # A_p
    T = up(a) * dn(i)
    return (1j * (T - T.dagger())).simplify()


def sector_ground(H, n_ones):
    """Lowest eigenvalue and eigenvector of H among basis states with n_ones ones."""
    idx = [k for k in range(2 ** H.n) if bin(k).count("1") == n_ones]
    w, V = np.linalg.eigh(H.matrix()[np.ix_(idx, idx)])
    psi = np.zeros(2 ** H.n, dtype=complex)
    psi[idx] = V[:, 0]
    return float(w[0]), psi


# reference energies quoted in the text (asserted in __main__)
E_PAIRING_L2 = 0.5 - np.sqrt(5) / 2        # one pair on two levels, g = 1
E_PAIRING_L4 = 0.6355484736                # two pairs on four levels, g = 1
E_UCCD_L4 = 0.6369869800                   # four pair excitations from |1100>


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print("=== The 2 x 2 Hamiltonian of Sec. 2.9, H = a I + b Z + c X")
    for lam in (0.0, 0.5, 1.0):
        H = two_level(lam)
        w = np.linalg.eigvalsh(H.matrix())
        assert abs(w[0] - two_level_exact(lam)) < 1e-12
        print(f"lambda = {lam:3.1f}: {H}   eigenvalues {w}")
    # the trace formula gives the same coefficients from the matrix
    M = np.array([[E1 + V11, V12], [V12, E2 + V22]])
    assert PauliSum.from_matrix(M).terms == two_level(1.0).terms
    print("PauliSum.from_matrix of the 2 x 2 matrix:", PauliSum.from_matrix(M))

    print("\n=== The 4 x 4 Hamiltonian, H = diag(0, 2.5, 6.5, 7) + lambda (2 XX + 3 ZZ)")
    for lam in (0.0, 0.4, 0.41, 1.0):
        H = two_qubit(lam)
        w, V = np.linalg.eigh(H.matrix())
        parity = np.real(np.vdot(V[:, 0], PauliSum({"ZZ": 1.0}).matrix() @ V[:, 0]))
        print(f"lambda = {lam:4.2f}: eigenvalues {w}   <ZZ> in the ground state {parity:+.0f}")
    print(two_qubit(1.0))
    print("matrix at lambda = 1:\n", two_qubit(1.0).matrix().real)

    print("\n=== The pairing model, xi = g = 1")
    H2 = pairing_compact(2)
    print("L = 2, one qubit per level:", H2)
    E, _ = sector_ground(H2, 1)
    assert abs(E - E_PAIRING_L2) < 1e-12
    print(f"   one pair: E0 = {E:.6f}")
    for name, H, ones in (("one qubit per level  ", pairing_compact(4), 2),
                          ("one qubit per orbital", pairing_orbital(4), 4)):
        E, psi = sector_ground(H, ones)
        n_strings = sum(1 for k in H.terms if set(k) != {"I"})
        print(f"L = 4, {name}: {H.n} qubits, {n_strings} strings besides the identity, "
              f"largest weight {H.max_weight()}, E0 = {E:.10f}")
        assert abs(E - E_PAIRING_L4) < 1e-9
