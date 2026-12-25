"""Half-filled four-site Hubbard ring in the spin-major Jordan--Wigner order.

The eight occupation qubits are ordered (0 up,...,3 up,0 down,...,3 down).
A state is stored on the invariant N_up = N_down = 2 sector. Index 6*i+j
labels the occupied sites BASIS[i] for up spins and BASIS[j] for down spins.
The amplitudes are coefficients of creation operators in that same order.
There is no spin, momentum or reflection projection during either path.
"""
from itertools import combinations

import numpy as np


BASIS = tuple(combinations(range(4), 2))
U = 4.
NDOUBLE = np.array([len(set(p).intersection(q)) for p in BASIS for q in BASIS])
D = np.diag(U * NDOUBLE)


def _hop(p, q):
    """One-spin hopping -c_p^dag c_q + h.c. with the fermionic sign."""
    matrix = np.zeros((6, 6))
    for j, occupied in enumerate(BASIS):
        if (p in occupied) == (q in occupied):
            continue
        final = tuple(sorted(set(occupied) ^ {p, q}))
        between = sum(min(p, q) < r < max(p, q) for r in occupied)
        matrix[BASIS.index(final), j] = -(-1.)**between
    return matrix


def _both_spins(matrix):
    identity = np.eye(6)
    return np.kron(matrix, identity) + np.kron(identity, matrix)


# On this particular ring the two one-body matching matrices commute.
# Their second-quantized sums commute as well, even at unequal weights.
_EVEN = (_hop(0, 1), _hop(2, 3))
_ODD = (_hop(1, 2), _hop(3, 0))
K_EVEN = _both_spins(sum(_EVEN))
K_ODD = _both_spins(sum(_ODD))
K = K_EVEN + K_ODD
H = K + D


def wedge(u, v):
    """Six amplitudes of two occupied orthonormal orbitals in site order."""
    return np.array([u[i]*v[j] - u[j]*v[i] for i, j in BASIS])


# The kinetic energy minimum is degenerate. Fill a twice and couple the
# unpaired b and c to a singlet. The plus sign is for spin-major order.
A = np.ones(4) / 2
B = np.array([1., 0., -1., 0.]) / np.sqrt(2)
C = np.array([0., 1., 0., -1.]) / np.sqrt(2)
_AB, _AC = wedge(A, B), wedge(A, C)
REF = (np.kron(_AB, _AC) + np.kron(_AC, _AB)) / np.sqrt(2)


def reference_block():
    """Orthonormal columns for the open-shell input sorted by doublon count.

    K and D preserve their span. The growth path can leave this subspace.
    This is a diagnostic, never a truncation of the state during simulation.
    """
    columns = REF[:, None] * (NDOUBLE[:, None] == np.arange(3))
    return columns / np.linalg.norm(columns, axis=0)


# A concrete reference circuit starts in orbital order (b,a,d,c) per spin,
# with d = (1,-1,1,-1)/2. Fill both a's. On (b_up,c_up,b_down,c_down)
# prepare (|1001> + |0110>)/sqrt(2) with a Hadamard, 3 CNOTs and X gates.
# Both determinants pick up the same overall sign from (b,a) vs. (a,b).
# Per spin, apply the following real orbital maps to adjacent slots:
#  (1,2) -> (a+d,a-d)/sqrt(2) = (u,v)
#  (0,1) -> (u+b,u-b)/sqrt(2),   (2,3) -> (v+c,v-c)/sqrt(2)
#  (1,2) -> exchange the two middle slots by a fermionic swap.
# Each map is a Givens rotation and possible single-mode sign flips.
# Its action on |11> includes the determinant. Each two-mode rotation
# costs two CNOTs (an XY rotation up to local phases), including the swap.
REF_CNOT = 3 + 2 * 4 * 2
RAMP_SEED_CNOT = REF_CNOT
SEED_CNOT = 2 * 3


# For any allowed wrap hop exactly one site in between is occupied in that
# spin block. The boundary string therefore replaces -1 by +1 in _hop.
# This reduction lets all eight hops use two-CNOT XY gates. A Bell
# transform (H on wire 0 then CNOT), followed by Rx(pi/2) on both wires,
# conjugates ZI, IZ into XX, YY. Its inverse, two Rz rotations, then the
# transform implement the bond. At N=4,
# D=4I+sum_i Z_(i,up) Z_(i,down). The phase of 4I is retained on a control.
# For a controlled step each XX or YY term and each ZZ term costs four
# CNOTs via a parity ladder and a controlled rotation. Do not merge layers
# across time steps, in keeping with the other benchmark constructions.
K_CNOT = 8 * 2
D_CNOT = 4 * 2
RAMP_CNOT = GROWTH_CNOT = K_CNOT + 2 * D_CNOT
CONTROLLED_CNOT = 8 * 2 * 4 + 2 * 4 * 4


def seed():
    """Ground state of two isolated two-site dimers, at the final U.

    For one dimer write the site of the up electron and the site of the
    down electron as two logical bits. In the symmetric separated and
    symmetric doubly occupied basis the matrix is [[0,-2],[-2,U]].
    An Ry followed by a CNOT prepares the two Schmidt coefficients
    (sin(theta)+cos(theta), sin(theta)-cos(theta))/sqrt(2) on |00>,|11>.
    Apply H on each logical bit, then encode each bit by a CNOT and X
    into a complementary pair of physical occupation bits (three CNOTs
    per dimer). Reordering the two dimers introduces only a common sign.
    """
    theta = np.arctan2(4., U) / 2
    same, split = np.sin(theta), np.cos(theta)
    amplitudes = np.array([[same, split], [split, same]]) / np.sqrt(2)
    psi = np.zeros((6, 6))
    for i, (p, q) in enumerate(BASIS):
        for j, (r, s) in enumerate(BASIS):
            if p < 2 <= q and r < 2 <= s:
                psi[i, j] = amplitudes[p, r] * amplitudes[q-2, s-2]
    return psi.ravel()


def _kinetic(dt, odd):
    """Exact kinetic layer using h^3=h for each allowed single-spin hop."""
    identity = np.eye(6)
    matrix = identity
    for bonds, angle in ((_EVEN, dt), (_ODD, odd * dt)):
        for hop in bonds:
            gate = identity - 1j*np.sin(angle)*hop + (np.cos(angle)-1)*(hop @ hop)
            matrix = gate @ matrix
    return np.kron(matrix, matrix)


def _strang(dt, interaction, odd):
    """Evolve through D/2, both commuting hopping matchings, then D/2."""
    phases = np.exp(-.5j * dt * interaction * U * NDOUBLE)
    return phases[:, None] * _kinetic(dt, odd) * phases[None, :]


def step(dt):
    """Symmetric second-order step for the final interacting ring."""
    return _strang(dt, 1., 1.)


def _prepare(T, steps, join_dimers):
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive")
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    state = seed() if join_dimers else REF.copy()
    for k in range(steps):
        s = np.sin(np.pi * (k + .5) / (2*steps))**2
        interaction, odd = (1., s) if join_dimers else (s, 1.)
        state = _strang(T / steps, interaction, odd) @ state
    return state


def ramp(T=5., steps=40):
    """Start in REF and switch on U as sin²(pi t/2T) at midpoint times."""
    return _prepare(T, steps, False)


def growth(T=5., steps=40):
    """Keep U and dimer hopping fixed, switch on links (1,2) and (3,0)."""
    return _prepare(T, steps, True)


if __name__ == "__main__":
    values, states = np.linalg.eigh(H)
    print(f"Sector dimension {len(H)}, E0 = {values[0]:.10f}")
    print("Input or path   T  slices   ground weight    energy excess")
    for name, psi in (("Open shell", REF), ("Two dimers", seed())):
        print(f"{name:14s}  -       -   {abs(states[:, 0] @ psi)**2:.9f}    "
              f"{psi @ H @ psi - values[0]:.8f}")
    for prepare in (ramp, growth):
        for duration in (5, 10, 20):
            n = 8 * duration
            psi = prepare(duration, n)
            print(f"{prepare.__name__:14s} {duration:2d}    {n:4d}   "
                  f"{abs(states[:, 0] @ psi)**2:.9f}    "
                  f"{np.vdot(psi, H @ psi).real - values[0]:.8f}")
