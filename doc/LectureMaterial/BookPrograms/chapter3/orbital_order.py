"""Chapter 3. Fermionic permutations and matched Pauli rotation circuits.

order[j] is the OLD orbital on NEW wire j. Wire 0 is the leftmost bit.
In the Hubbard examples the old order is (0 up, 0 down, 1 up, 1 down, ...).
The same sequence of adjacent fermionic swaps acts on states and conjugates
operators. A reordering at compilation time need not be applied to the device.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from circuit import Circuit
from gates import CZ, SWAP
from pauli import PauliSum, string_matrix
from pauli_circuits import gate_counts, trotter_step
from statevector import StateVector


def _integer(i):
    return isinstance(i, (int, np.integer)) and not isinstance(i, bool)


def spin_order(L):
    """Group the up orbitals before the down orbitals on L Hubbard sites."""
    if not _integer(L) or L < 1:
        raise ValueError("L must be a positive integer")
    return tuple(range(0, 2*L, 2)) + tuple(range(1, 2*L, 2))


def _permutation(order):
    order = tuple(order)
    if not order or not all(map(_integer, order)) or sorted(order) != list(range(len(order))):
        raise ValueError("Expected a permutation of 0 through n-1")
    return order


def adjacent_swaps(order):
    """Return the left wire of each adjacent exchange in execution order.

    Insert each desired orbital at its destination. The number of exchanges
    equals the inversion count of the permutation.
    """
    order = _permutation(order)
    here = list(range(len(order)))
    swaps = []
    for dest, orbital in enumerate(order):
        for j in range(here.index(orbital) - 1, dest - 1, -1):
            here[j], here[j+1] = here[j+1], here[j]
            swaps.append(j)
    return tuple(swaps)


def reorder_circuit(order, fermionic=True):
    """Explicit SWAP and CZ gates. Omit CZ only to demonstrate the sign error."""
    order = tuple(order)
    circuit = Circuit(len(order))
    for j in adjacent_swaps(order):
        circuit.swap(j, j+1)
        if fermionic:
            circuit.cz(j, j+1)
    return circuit


def _vector(psi, n):
    x = np.asarray(psi, dtype=complex)
    if x.shape != (2**n,) or not np.isfinite(x).all():
        raise ValueError("Expected a finite vector with 2**n entries")
    return x


def _apply(circuit, psi):
    # StateVector(n, psi) would normalize psi. Preserve linearity, e.g. on H psi.
    state = StateVector(circuit.n)
    state.psi[:] = _vector(psi, circuit.n)
    return circuit.run(state).psi


def reorder_state(psi, order, fermionic=True):
    """Apply the mode permutation to a small state vector, preserving its norm."""
    return _apply(reorder_circuit(order, fermionic), psi)


@lru_cache(maxsize=16)
def _conjugate_pair(pair):
    """Conjugation by F = SWAP CZ sends each two-letter word to one signed word."""
    F = SWAP @ CZ
    local = PauliSum.from_matrix(F @ string_matrix(pair) @ F.conj().T)
    ((label, sign),) = local.terms.items()
    return label, sign


def reorder_pauli(H, order):
    """Compute F H F^dagger for the complete permutation, term by term.

    Only the two letters on the exchanged wires change in an elementary
    swap. Keep each coefficient's sign and its position in the sequence.
    The operator may have complex coefficients, e.g. an annihilator.
    """
    order = tuple(order)
    if len(order) != H.n:
        raise ValueError("Permutation length must equal the Pauli register size")
    swaps = adjacent_swaps(order)
    terms = {}
    for label, coeff in H.terms.items():
        for j in swaps:
            pair, sign = _conjugate_pair(label[j:j+2])
            label = label[:j] + pair + label[j+2:]
            coeff *= sign
        terms[label] = coeff
    return PauliSum(terms, H.n)


def sorted_terms(H):
    """Sort labels lexically, irrespective of which physical hop they describe."""
    return PauliSum(sorted(H.terms.items()), H.n)


def grouped_hubbard(H):
    """Order a real Jordan-Wigner Hubbard sum by physical operations.

    First apply diagonal terms in lexical order. For each endpoint pair
    (p, q), in increasing tuple order, apply X Z...Z X then Y Z...Z Y.
    Their equal coefficients ensure that the two rotations together
    conserve particle number. For matched steps, group in the original
    basis once, then call reorder_pauli on that ordered sum.
    """
    diagonal, hops = {}, {}
    for label, coeff in H.terms.items():
        if not np.isfinite(coeff) or abs(np.imag(coeff)) > 1e-12:
            raise ValueError("Expected a Hermitian Hubbard sum")
        endpoints = [j for j, c in enumerate(label) if c in "XY"]
        if not endpoints:
            diagonal[label] = coeff
            continue
        if len(endpoints) != 2:
            raise ValueError("A hop needs two endpoints")
        p, q = endpoints
        letter = label[p]
        if label != "I"*p + letter + "Z"*(q-p-1) + letter + "I"*(H.n-q-1):
            raise ValueError("Expected X Z...Z X or Y Z...Z Y")
        hops.setdefault((p, q), {})[letter] = (label, coeff)
    terms = sorted(diagonal.items())
    for _, pair in sorted(hops.items()):
        if len(pair) != 2 or abs(pair["X"][1] - pair["Y"][1]) > 1e-12:
            raise ValueError("Each hop needs X and Y strings with equal coefficients")
        terms.extend([pair["X"], pair["Y"]])
    return PauliSum(terms, H.n)


def split_hubbard(H):
    """Deliberately separate a hop's rotations to demonstrate sector leakage.

    Starting from grouped_hubbard, keep the diagonal terms first, follow
    with all X-ended hops in endpoint order, then all Y-ended partners.
    """
    terms = grouped_hubbard(H).terms
    diagonal = [p for p in terms if "X" not in p and "Y" not in p]
    x = [p for p in terms if "X" in p]
    y = [p for p in terms if "Y" in p]
    return PauliSum({p: terms[p] for p in diagonal+x+y}, H.n)


def gadget_step(H, psi, dt=0.1):
    """Apply one first-order step including the known scalar phase."""
    circuit = trotter_step(H, dt, order=1)
    identity = H.terms.get("I"*H.n, 0).real
    return np.exp(-1j * identity * dt) * _apply(circuit, psi)


def step_cost(H):
    """Return (gates, CNOTs, logical depth) for the unsimplified Pauli gadgets.

    The CNOT ladders assume arbitrary connectivity. No permutation gates,
    routing, preparation or gates implementing an external control are counted.
    """
    return gate_counts(trotter_step(H, 1., order=1))


def hubbard_leakage(psi, order):
    """Probability outside N_up = N_down = L/2 in the given orbital order."""
    order = _permutation(order)
    n = len(order)
    if n % 4:
        raise ValueError("Balanced half filling requires an even number of sites")
    x = _vector(psi, n)
    if not np.isclose(np.linalg.norm(x), 1., rtol=0., atol=1e-10):
        raise ValueError("Expected a normalized state")
    indices = np.arange(x.size)
    counts = np.zeros((2, x.size), dtype=int)
    for j, orbital in enumerate(order):
        counts[orbital % 2] += (indices >> (n-1-j)) & 1
    return float(np.linalg.norm(x[np.any(counts != n//4, axis=0)])**2)
