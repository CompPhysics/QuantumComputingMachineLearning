"""Common four-level, two-pair benchmark for Chapters 4–7 (NumPy only).

The six coordinates label occupied levels, in the order given by BASIS.
Level p has single-particle energy p and a pair there costs 2p. The
interaction is -(g/2) sum_{p,q} P_p^dagger P_q, including p=q. We retain
the absolute energy origin so that the phase in a controlled evolution is
correct. The six-dimensional matrices simulate the invariant sector of
the four-qubit compact encoding. Gate counts refer to that encoding.
"""

import numpy as np


BASIS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
REF = np.array([1., 0., 0., 0., 0., 0.])  # |1100>, level 0 on the left
_I = np.eye(len(BASIS))
_FREE = np.array([2.0 * (p + q) for p, q in BASIS])
_N_OLD = np.array([sum(p < 2 for p in occupied) for occupied in BASIS])
_MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

# Each Strang step has five matchings, two disjoint bonds per matching.
# Both preparations use the three-CNOT bond of Chapter 4. For a controlled step
# we use Chapter 7's Pauli ladders: four CNOTs for each controlled XX or
# YY and two per controlled Rz on each level in both diagonal half-layers.
# The identity contribution needs a phase on the control and no CNOTs.
# We count independent steps without merging adjacent diagonal layers.
RAMP_CNOT = 5 * 2 * 3
CONTROLLED_CNOT = 5 * 2 * 2 * 4 + 2 * 4 * 2


def _transfer(p, q):
    """P_p^dagger P_q + P_q^dagger P_p with a spectator pair in r."""
    A = np.zeros_like(_I)
    for r in range(4):
        if r != p and r != q:
            i = BASIS.index(tuple(sorted((p, r))))
            j = BASIS.index(tuple(sorted((q, r))))
            A[i, j] = A[j, i] = 1.
    return A


_BONDS = tuple(tuple(_transfer(p, q) for p, q in layer) for layer in _MATCHINGS)
_HOP = sum(A for layer in _BONDS for A in layer)


def hamiltonian(g=1.0):
    """Pairing Hamiltonian in BASIS. The two diagonal pair terms sum to -g."""
    return np.diag(_FREE - g) - (g / 2) * _HOP


H = hamiltonian()


def _rotation(A, angle):
    """Exact bond evolution exp(i angle A), where angle = g * duration / 2."""
    # A swaps the two states in each active doublet and vanishes otherwise.
    # Thus A^3 = A, and the exponential reduces to a quadratic polynomial.
    return _I + 1j * np.sin(angle) * A + (np.cos(angle) - 1) * (A @ A)


def _strang(dt, g_old, g_new):
    """Keep g_old on levels 0 and 1, use g_new whenever level 2 or 3 occurs."""
    # For each occupied level p the diagonal p=q contribution is -g_p/2.
    diagonal = _FREE - (g_old * _N_OLD + g_new * (2 - _N_OLD)) / 2
    D = np.diag(np.exp(-0.5j * dt * diagonal))
    (a01, a23), (a02, a13), (a03, a12) = _BONDS
    half = g_new * dt / 4
    A = _rotation(a01, g_old * dt / 4) @ _rotation(a23, half)
    B = _rotation(a02, half) @ _rotation(a13, half)
    C = _rotation(a03, 2 * half) @ _rotation(a12, 2 * half)
    return D @ A @ B @ C @ B @ A @ D


def step(dt, g=1.0):
    """Return the 6 x 6 Strang approximation to exp(-i H(g) dt).

    The order is D/2, M1/2, M2/2, M3, M2/2, M1/2, D/2, with
    the same matching order as adiabatic.pairing_pieces in Chapter 4.
    Negative dt gives the adjoint, as required for signed filter times.
    """
    return _strang(dt, g, g)


def _prepare(T, steps, keep_old):
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    psi = REF.copy()
    dt = T / steps
    for j in range(steps):
        g = np.sin(np.pi * (j + 0.5) / (2 * steps)) ** 2
        psi = _strang(dt, 1.0 if keep_old else g, g) @ psi
    return psi


def ramp(T=5., steps=40):
    """Evolve REF with g(t) = sin²(pi t / (2T)), sampled at step midpoints."""
    return _prepare(T, steps, keep_old=False)


def growth(T=5., steps=40):
    """Add levels 2 and 3 together, with all one-particle energies present.

    The old block has unit pairing strength throughout. Terms involving
    either new level, including its diagonal pair energy, follow the same
    smooth schedule as ramp. Both preparations cost RAMP_CNOT per step.
    """
    return _prepare(T, steps, keep_old=True)


if __name__ == "__main__":
    energies, vectors = np.linalg.eigh(H)
    ground = vectors[:, 0]
    print("Occupied pairs:", BASIS)
    print("Energies:", energies)
    print(f"Reference ground-state probability: {abs(ground @ REF)**2:.10f}")
    print(f"CNOTs per step: ramp or growth {RAMP_CNOT}, controlled {CONTROLLED_CNOT}")
    print("Path     T    steps      infidelity     energy error")
    for prepare in (ramp, growth):
        for T in (5, 10):
            psi = prepare(T, 40)
            infidelity = 1 - abs(ground @ psi)**2
            error = np.vdot(psi, H @ psi).real - energies[0]
            print(f"{prepare.__name__:7s} {T:2d}    40       {infidelity:.7e}   {error:.7e}")
