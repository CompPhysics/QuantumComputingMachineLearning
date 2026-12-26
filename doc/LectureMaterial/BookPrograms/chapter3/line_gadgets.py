"""Section 3.10. Pauli rotations on a line of qubits, without ancillas.

Only adjacent CNOTs are used. The physical layout is restored after every
rotation. These are two explicit constructions, not compiler lower bounds.
"""
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "common")]
from circuit import Circuit
from pauli_circuits import pauli_rotation


def _method(method):
    if method not in ("swap", "parity"):
        raise ValueError("Use 'swap' or 'parity'")


def zz_rotation(n, p, q, theta, method="parity"):
    """Return exp(-i theta Z_p Z_q). Spectator qubits may be entangled.

    The list of CNOTs computes x_p XOR x_q into q. Reversing the list
    after Rz restores every input bit, including the intervening bits.
    """
    _method(method)
    if (not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool)
                for i in (n, p, q)) or not 0 <= p < q < n):
        raise ValueError("Expected integer wire indices 0 <= p < q < n")
    if not np.isreal(theta) or not np.isfinite(theta):
        raise ValueError("Expected a real finite angle")
    n, p, q = map(int, (n, p, q))
    if method == "swap":
        # Physically route an already encoded qubit. These are ordinary
        # SWAPs, each decomposed into three CNOTs. The orbital basis is fixed.
        ladder = []
        for j in range(p, q-1):
            ladder.extend([(j, j+1), (j+1, j), (j, j+1)])
        ladder.append((q-1, q))
    else:
        # Before the forward ladder, replace x_j by x_j XOR x_{j-1}
        # for j=q,...,p+2. XOR of all the resulting bits telescopes.
        ladder = [(j, j+1) for j in range(q-1, p, -1)]
        ladder.extend((j, j+1) for j in range(p, q))
    circuit = Circuit(n)
    for control, target in ladder:
        circuit.cnot(control, target)
    circuit.rz(2*float(np.real(theta)), q)
    for control, target in reversed(ladder):
        circuit.cnot(control, target)
    return circuit


def line_step(H, dt, method="parity"):
    """One first-order step, preserving the supplied Pauli factor order.

    Handles any contiguous support and isolated ZZ endpoints, as in the
    Jordan-Wigner Hubbard sum. As in trotter_step, omit the identity phase.
    """
    _method(method)
    if not np.isreal(dt) or not np.isfinite(dt):
        raise ValueError("Expected a real finite step length")
    circuit = Circuit(H.n)
    for word, h in H.terms.items():
        if abs(np.imag(h)) > 1.e-12 or not np.isfinite(h):
            raise ValueError("Expected a finite Hermitian Hamiltonian")
        support = [i for i, s in enumerate(word) if s != "I"]
        if not support:
            continue
        p, q = support[0], support[-1]
        theta = float(np.real(h*dt))
        if q-p+1 == len(support):
            pauli_rotation(circuit, word, theta)
        elif len(support) == 2 and word[p] == word[q] == "Z":
            circuit.append(zz_rotation(H.n, p, q, theta, method))
        else:
            raise ValueError("Noncontiguous support is implemented only for ZZ")
    return circuit
