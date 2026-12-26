"""Section 7.7.8. A reference circuit for the projected coarse Hamiltonian.

For the real orthonormal columns v_j = P|j_low> on n physical wires, the
operator A = sum_j (E_j - mu) |v_j><v_j| has commuting rank-one terms. We
implement each separately, without work wires or pruning. The exponential
cost of this construction makes it a small-system benchmark.
"""
from pathlib import Path
import sys

import numpy as np

programs = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(programs / d) for d in ("chapter5", "common")]
from circuit import Circuit
from mps_preparation import _multiplex_ry
from statevector import StateVector


def projector_cnots(n, rank):
    """Cost for rank supplied columns, including any with zero coefficient."""
    for x in (n, rank):
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
            raise ValueError("n and rank must be positive integers")
    size = 1 << int(n)
    if rank > size:
        raise ValueError("Too many orthogonal columns for the given register")
    return 3 * int(rank) * (size - 2)


def _load_real(v, n):
    """Build L with L|0...0> = v using the Chapter 5 Gray-code rotations."""
    circ = Circuit(n)
    for j in range(n):
        # For each j-bit prefix, split its amplitude according to the
        # norms of the two child subtrees. Preserve signs at the leaves.
        pairs = v.reshape(1 << j, 2, -1)
        xy = pairs[:, :, 0] if j == n - 1 else np.linalg.norm(pairs, axis=2)
        angles = 2 * np.arctan2(xy[:, 1], xy[:, 0])
        _multiplex_ry(circ, list(range(j)), j, angles)
    return circ


def _zero_phase(circ, angle):
    """Phase the all-zero ket by exp(-i angle), up to a scalar phase.

    Expand |0...0><0...0| as the product of (I+Z_j)/2. For each last
    occupied index j, a Gray cycle computes all parities of bit j with
    subsets of the preceding bits. Rotating by the same angle at every
    stop implements the equal coefficients of the nonidentity strings.
    """
    theta = 2 * angle / (1 << circ.n)
    circ.rz(theta, 0)
    for j in range(1, circ.n):
        gray = [k ^ (k >> 1) for k in range(1 << j)]
        for g, following in zip(gray, gray[1:] + [0]):
            circ.rz(theta, j)
            # Exactly one control changes, including on the closing edge.
            circ.cnot(j - (g ^ following).bit_length(), j)


def projected_circuit(vectors, values, time):
    """Return exp(-i time A) up to exp(+i time sum(values)/2**n).

    vectors has shape (2**n, rank), in computational order on the full
    physical register. values are the shifted coarse energies E_j - mu.
    This global phase convention is for an uncontrolled path only.
    """
    V, w, t = map(np.asarray, (vectors, values, time))
    if V.ndim != 2 or w.shape != (V.shape[1],) or t.ndim != 0:
        raise ValueError("Expected a matrix, one energy per column and a scalar time")
    if any(not np.isfinite(a).all() or np.any(np.abs(a.imag) > 1.e-13)
           for a in (V, w, t)):
        raise ValueError("Expected finite real columns, energies and time")
    V, w, t = V.real, w.real, float(t.real)
    size, rank = V.shape
    if size < 2 or size & (size - 1) or not 1 <= rank <= size:
        raise ValueError("Expected one or more columns on a nonempty qubit register")
    if not np.allclose(V.T @ V, np.eye(rank), atol=1.e-11, rtol=0):
        raise ValueError("The prolonged coarse eigenstates must be orthonormal")
    n = size.bit_length() - 1
    circ = Circuit(n)
    for v, energy in zip(V.T, w):
        load = _load_real(v, n)
        circ.append(load.inverse())
        _zero_phase(circ, t * energy)
        circ.append(load)
    return circ


def self_test():
    """Compare gates and counts with the analytic action on complex inputs."""
    rng = np.random.default_rng(80708)
    for n, rank in [(1, 1), (2, 3), (4, 2), (8, 4)]:
        d = 1 << n
        V, _ = np.linalg.qr(rng.normal(size=(d, rank)))
        w = np.linspace(-1.4, 0.9, rank)
        t = -.73
        circ = projected_circuit(V, w, t)
        assert sum(bool(g.controls) for g in circ.gates) == projector_cnots(n, rank)
        np.testing.assert_allclose(_load_real(V[:, 0], n).run().psi, V[:, 0], atol=1.e-12)
        x = rng.normal(size=d) + 1j*rng.normal(size=d)
        x /= np.linalg.norm(x)
        expected = x + V @ (np.expm1(-1j*t*w) * (V.T @ x))
        actual = circ.run(StateVector(n, x)).psi
        np.testing.assert_allclose(actual, np.exp(1j*t*w.sum()/d)*expected,
                                   rtol=0, atol=1.e-11)

    # Sparse states with exact zero subtrees and a zero coefficient.
    V = np.eye(8)[:, [1, 5, 7]]
    w = np.array([0., -2., 3.])
    circ = projected_circuit(V, w, 1.)
    target = np.diag(np.exp(-1j*(V @ w - w.sum()/8)))
    np.testing.assert_allclose(circ.unitary(), target, rtol=0, atol=1.e-12)
    assert sum(bool(g.controls) for g in circ.gates) == projector_cnots(3, 3)


if __name__ == "__main__":
    self_test()
    print("Projected coarse-circuit checks passed.")
