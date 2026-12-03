"""Appendix A, Sec. A.6: VQE for the pairing model with the notes' own code.

The reference implementation of the comparison with Qiskit and the QDK:

* one pair on two levels in the compact encoding (two qubits, Eq.
  4.jwpairingtwolevels): one pair excitation from |10> is exact;
* two pairs on four levels, g = 1, in both encodings -- one qubit per level
  (4 qubits, 16 strings) and one qubit per spin-orbital (8 qubits, 60 strings)
  -- with the four pair excitations of unitary coupled cluster (UCCD) and with
  all six pair transfers, which is exact (Table A.pairing);
* the same two circuits as functions of the pairing strength g
  (Table A.pairingscan), and their CNOT counts with the rule of Sec. 3.8,
  2(w - 1) CNOTs for a Pauli rotation of weight w.

``vqe_pairing`` has counterparts of the same name in qiskit_pairing.py and
qdk_pairing.py.  All minimizations start from the reference determinant
(all angles zero) and use BFGS with the four-term parameter-shift rule.
About five seconds; the 8-qubit runs dominate.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from pauli import weight
from vqe import VQE, PauliRotationAnsatz
from tutorial_models import (pairing_compact, pairing_orbital, pair_generator, orbital_pair_generator,
                             sector_ground, E_PAIRING_L2, E_PAIRING_L4, E_UCCD_L4)

G_VALUES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def pair_list(L, n_pairs, ansatz="uccd"):
    """Pairs (i, a) of levels in the order the gates are applied.
    'uccd': every occupied level i to every empty level a;
    'all':  in addition the transfers among the occupied and among the empty levels."""
    occ, virt = range(n_pairs), range(n_pairs, L)
    pairs = [(i, a) for i in occ for a in virt]
    if ansatz == "all":
        pairs += [(i, j) for i in occ for j in occ if i < j] + [(a, b) for a in virt for b in virt if a < b]
    return pairs


def build(L, n_pairs, g, encoding, ansatz):
    """Hamiltonian (PauliSum), ansatz object and number of ones of the physical sector."""
    pairs = pair_list(L, n_pairs, ansatz)
    if encoding == "compact":
        H = pairing_compact(L, g)
        reference = "1" * n_pairs + "0" * (L - n_pairs)
        gens = [pair_generator(L, i, a) for i, a in pairs]
    else:
        H = pairing_orbital(L, g)
        reference = "1" * (2 * n_pairs) + "0" * (2 * (L - n_pairs))
        gens = [orbital_pair_generator(2 * L, i, a) for i, a in pairs]
    return H, PauliRotationAnsatz(H.n, reference, gens), reference.count("1")


def vqe_pairing(L=4, n_pairs=2, g=1.0, encoding="compact", ansatz="uccd"):
    """Returns (energy, angles, number of energy evaluations, overlap with the exact ground state)."""
    H, circuit, ones = build(L, n_pairs, g, encoding, ansatz)
    vqe = VQE(H, circuit)
    theta, E = vqe.bfgs(np.zeros(circuit.n_params))
    _, exact = sector_ground(H, ones)
    return E, theta, vqe.n_energy, abs(np.vdot(exact, circuit.state(theta))) ** 2


def cnot_count(L, n_pairs, encoding, ansatz):
    """2(w - 1) CNOTs per Pauli rotation of weight w, Fig. 4.gadget."""
    _, circuit, _ = build(L, n_pairs, 1.0, encoding, ansatz)
    return sum(2 * (weight(label) - 1) for G in circuit.generators for label in G.terms)


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=120)

    print("=== One pair on two levels, compact encoding: H = II/2 + ZI/4 - 3 IZ/4 - (XX + YY)/4")
    E, theta, n_eval, overlap = vqe_pairing(2, 1, 1.0, "compact", "uccd")
    print(f"E = {E:.6f}  (exact {E_PAIRING_L2:.6f}), theta = {theta[0]:.4f}, {n_eval} energy evaluations")
    assert abs(E - E_PAIRING_L2) < 1e-10 and abs(theta[0] - 0.2318) < 1e-4

    print("\n=== Two pairs on four levels, g = 1 (exact ground state 0.6355484736)")
    print(f"{'encoding':>8} {'qubits':>6} {'ansatz':>22} {'param.':>6} {'CNOT':>5} {'E_VQE':>12} {'error':>9} {'overlap':>9} {'eval.':>6}")
    results = {}
    for encoding, qubits in (("compact", 4), ("orbital", 8)):
        for ansatz, name in (("uccd", "4 pair excitations"), ("all", "6 pair transfers")):
            E, theta, n_eval, overlap = vqe_pairing(4, 2, 1.0, encoding, ansatz)
            results[encoding, ansatz] = (E, theta)
            exact = sector_ground(build(4, 2, 1.0, encoding, ansatz)[0], qubits // 2)[0]
            print(f"{encoding:>8} {qubits:6d} {name:>22} {len(theta):6d} {cnot_count(4, 2, encoding, ansatz):5d} "
                  f"{E:12.8f} {abs(E - exact):9.1e} {overlap:9.6f} {n_eval:6d}")
    assert abs(results["compact", "uccd"][0] - E_UCCD_L4) < 1e-8
    assert abs(results["orbital", "uccd"][0] - E_UCCD_L4) < 1e-8
    assert abs(results["compact", "all"][0] - E_PAIRING_L4) < 1e-8
    assert abs(results["orbital", "all"][0] - E_PAIRING_L4) < 1e-8
    assert np.allclose(results["compact", "uccd"][1], results["orbital", "uccd"][1], atol=1e-6)
    print("UCCD angles theta_ia for (i,a) = (0,2), (0,3), (1,2), (1,3):", results["compact", "uccd"][1])
    print("the two encodings give the same angles: the seniority-zero states are the same vectors")

    print("\n=== Against the pairing strength g (compact encoding)")
    print(f"{'g':>5} {'exact':>11} {'reference':>10} {'UCCD':>11} {'error':>9} {'six transfers':>14} {'error':>9}")
    for g in G_VALUES:
        H, _, ones = build(4, 2, g, "compact", "uccd")
        exact, _ = sector_ground(H, ones)
        E_ref = np.real(H.matrix()[0b1100, 0b1100])
        E4 = vqe_pairing(4, 2, g, "compact", "uccd")[0]
        E6 = vqe_pairing(4, 2, g, "compact", "all")[0]
        print(f"{g:5.2f} {exact:11.6f} {E_ref:10.4f} {E4:11.6f} {E4 - exact:9.1e} {E6:14.6f} {abs(E6 - exact):9.1e}")
        assert E4 >= exact - 1e-10 and abs(E6 - exact) < 1e-8
