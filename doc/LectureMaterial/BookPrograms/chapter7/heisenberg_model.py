"""Four-site antiferromagnetic ring, J=1. Dynamics and measured VQE.

Each row of amplitudes describes a state of four qubits in the S_z=0
sector. The one bits in BASIS denote down spins, with site zero leftmost.
All entangling costs refer to the four physical wires. No symmetry
projection or postselection is used.
"""
from itertools import combinations
import numpy as np

BASIS = tuple(combinations(range(4), 2))
MATCHINGS = (((0, 1), (2, 3)), ((1, 2), (3, 0)))
_I = np.eye(len(BASIS))
NEEL = _I[BASIS.index((1, 3))]                            # |0101>
REF = np.array([0., 1., -1., -1., 1., 0.]) / 2          # |s01>|s23>

# Each singlet needs one CNOT. The symmetric step contains six exchange
# gates, charged as three CNOTs directly or three controlled Pauli
# rotations of four CNOTs each. The staggered field needs only local Zs.
REF_CNOT = SEED_CNOT = 2
CONTROLLED_CNOT = 6 * 3 * 4
RAMP_CNOT = 6 * 3
CNOT_PER_ANSATZ = REF_CNOT + 4 * 3
TRAINING_SCHEDULE = (256, 1024, 4096)


def _swap(p, q):
    """Column j moves the two down spins according to the transposition."""
    site = list(range(4))
    site[p], site[q] = site[q], site[p]
    out = [BASIS.index(tuple(sorted((site[i], site[j])))) for i, j in BASIS]
    return _I[:, out]


_SWAPS = tuple(tuple(_swap(*pair) for pair in group) for group in MATCHINGS)
# S_i . S_j = P_ij / 2 - I / 4. The scalar matters under control.
EVEN, ODD = tuple((p + q - _I) / 2 for p, q in _SWAPS)
H = EVEN + ODD


def _exchange(x, angle, group):
    """Apply the disjoint exchange bonds to rows with scalar or batched angles."""
    t = np.asarray(angle)[..., None]
    c, s = np.cos(t / 2), -1j * np.sin(t / 2)
    for swap in _SWAPS[group]:
        x = c * x + s * (x @ swap)
    return np.exp(.5j * t) * x


def _strang(dt, even, odd):
    half = _exchange(_I, dt * even / 2, 0)
    return half @ _exchange(_I, dt * odd, 1) @ half


def step(dt):
    """Symmetric second-order product for one interval of the final ring."""
    return _strang(dt, 1., 1.)


# Every measured sign string supplies all four nearest-neighbor products.
_SIGNS = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
_INDEX = [sum(8 >> i for i in down) for down in BASIS]
_FIELD = -_SIGNS[_INDEX] @ np.array([1., -1., 1., -1.]) / 2
_SCORE = (_SIGNS[:, 0]+_SIGNS[:, 2]) * (_SIGNS[:, 1]+_SIGNS[:, 3]) / 4
_HADAMARD = np.column_stack([_SIGNS[:, i]*_SIGNS[:, j] for i, j in BASIS]) / 4


def _prepare(T, steps, grow):
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    psi = REF.copy() if grow else NEEL.copy()
    dt = T / steps
    for k in range(steps):
        s = np.sin(np.pi * (k + .5) / (2 * steps))**2
        if grow:
            psi = _strang(dt, 1., s) @ psi
        else:
            phase = np.exp(-.5j * dt * (1 - s) * _FIELD)
            psi = phase * (step(dt * s) @ (phase * psi))
    return psi


def ramp(T=5., steps=40):
    """From |0101>, interpolate (1-s) F + s H with F=-sum_i (-1)^i S_i^z."""
    return _prepare(T, steps, False)


def growth(T=5., steps=40):
    """From two singlets, interpolate EVEN + s ODD with s=sin²(pi t/(2T))."""
    return _prepare(T, steps, True)


def measure(states, shots, rng):
    """Three independent Z, X, Y histograms with 'shots' fresh copies each.

    The Y basis change adds a global phase -1 before the Hadamards for
    every weight-two string. X and Y therefore have the same distribution,
    including for complex states. Each draw retains whole-string covariance.
    """
    if not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer per basis")
    x = np.atleast_2d(np.asarray(states))
    if x.ndim != 2 or x.shape[1] != len(BASIS):
        raise ValueError("Expected six amplitudes per trial")
    pz = abs(x)**2
    if not np.allclose(pz.sum(axis=1), 1., atol=1.e-9, rtol=0):
        raise ValueError("Each state must be normalized")
    px = abs(x @ _HADAMARD.T)**2
    pz /= pz.sum(axis=1, keepdims=True)
    px /= px.sum(axis=1, keepdims=True)
    z = rng.multinomial(shots, pz)
    x = rng.multinomial(shots, px)
    y = rng.multinomial(shots, px)
    return (z @ _SCORE[_INDEX] + (x+y) @ _SCORE) / shots


def ansatz(angles):
    """One HVA layer exp(-i beta EVEN) exp(-i alpha ODD) |s01>|s23>."""
    t = np.atleast_2d(np.asarray(angles, dtype=float))
    if t.ndim != 2 or t.shape[1] != 2 or not np.all(np.isfinite(t)):
        raise ValueError("Expected (alpha, beta) per trial")
    return _exchange(_exchange(REF, t[:, 0], 1), t[:, 1], 0)


def vqe(trials, rng, schedule=TRAINING_SCHEDULE):
    """Minimize sampled energies one coordinate at a time.

    Both matching generators preserve total spin. In the total singlet
    space the two bonds are either both singlets or both triplets. The
    matching eigenvalues -3/2 and 1/2 give one harmonic in u=2*angle.
    Three shifts fit that sinusoid. Start beta at pi/4 so the first
    coordinate has a nonzero slope. Each sweep costs 2*3*3*shots copies.
    Return the states and training cost per trial, excluding fresh readout.
    """
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    angles = np.zeros((trials, 2))
    angles[:, 1] = np.pi / 4
    shifts = 2 * np.pi * np.arange(3) / 3
    cost = 0
    for shots in schedule:
        for j in range(2):
            probes = np.repeat(angles[:, None, :], 3, axis=1)
            probes[:, :, j] += shifts / 2
            energies = measure(ansatz(probes.reshape(-1, 2)), shots, rng)
            # For A+B cos(u)+C sin(u) this sum is proportional to B+iC.
            harmonic = energies.reshape(trials, 3) @ np.exp(1j * shifts)
            angles[:, j] += np.angle(-harmonic) / 2
            cost += 3 * 3 * shots
    return ansatz(angles), cost
