"""Finite-shot VQE for two pairs on four levels, g = xi = 1.

The classical simulator stores six amplitudes. Each shot represents a fresh
four-qubit circuit. The optimizer receives sampled energies only. For a fair
comparison with other state preparations, call measure again on the returned
states, budgeting that independent readout separately.
"""
import numpy as np

from pairing_dynamics import BASIS, H, REF


PAIRS = ((0, 2), (0, 3), (1, 2), (1, 3))
CNOT_PER_ANSATZ = 4 * len(PAIRS)  # two separate weight-two Pauli rotations per gate
TRAINING_SCHEDULE = (128, 512, 2048)  # shots per setting per energy, by sweep


def _connections(i, a):
    """The two rotations |i,p> <-> |a,p>, one for each possible spectator p."""
    index = {tuple(occupied): j for j, occupied in enumerate(BASIS)}
    return [(index[tuple(sorted((i, p)))], index[tuple(sorted((a, p)))])
            for p in range(4) if p not in (i, a)]


_ROTATIONS = tuple(_connections(i, a) for i, a in PAIRS)


def ansatz(angles):
    """Apply the four ordered UCCD transfers to |1100>, one row per trial."""
    theta = np.atleast_2d(np.asarray(angles, dtype=float))
    if theta.ndim != 2 or theta.shape[1] != len(PAIRS):
        raise ValueError("Expected four angles per trial")
    states = np.broadcast_to(np.asarray(REF).real, (len(theta), len(BASIS))).astype(float)
    for angle, connections in zip(theta.T, _ROTATIONS):
        c, s = np.cos(angle), np.sin(angle)
        for i, j in connections:
            u, v = states[:, i], states[:, j]
            states[:, i], states[:, j] = c * u - s * v, s * u + c * v
    return states


# A computational-basis outcome fixes the complete diagonal energy (identity
# included). An X or Y outcome b gives the common signs s_p = (-1)**b_p for
# all six pair correlators. Their score is -sum_{p<q} s_p s_q / 4.
_Z_SCORE = np.diag(H).real
_SIGNS = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
_XY_SCORE = (4 - _SIGNS.sum(axis=1)**2) / 8
_HADAMARD = np.column_stack([_SIGNS[:, i] * _SIGNS[:, j] for i, j in BASIS]) / 4


def measure(states, shots, rng):
    """Independent Z, X and Y batches of 'shots' each, returning one energy per row.

    Input shape is (trials, 6) or (6,). A multinomial draw samples the
    histogram of whole bit strings, retaining covariance within a setting.
    On this weight-two sector S-dagger on every qubit is the global phase -1.
    X and Y probabilities thus coincide even for complex states, but their
    samples must be independent.
    """
    if not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("shots must be a positive integer per setting")
    psi = np.atleast_2d(np.asarray(states))
    if psi.ndim != 2 or psi.shape[1] != len(BASIS):
        raise ValueError("Expected six amplitudes per trial")
    pz = np.abs(psi)**2
    if not np.allclose(pz.sum(axis=1), 1.0, atol=1e-9, rtol=0):
        raise ValueError("Each state must be normalized")
    pxy = np.abs(psi @ _HADAMARD.T)**2
    # Normalize away roundoff before drawing counts, including zero-probability bins.
    pz /= pz.sum(axis=1, keepdims=True)
    pxy /= pxy.sum(axis=1, keepdims=True)
    z = rng.multinomial(shots, pz)
    x = rng.multinomial(shots, pxy)
    y = rng.multinomial(shots, pxy)
    return (z @ _Z_SCORE + (x + y) @ _XY_SCORE) / shots


# With all other gates fixed, amplitudes are linear combinations of
# 1, cos(delta), sin(delta). Energies therefore contain frequencies 0, 1, 2.
# Discrete Fourier interpolation at five points gives the weights below.
_SHIFTS = np.arange(5) * (2 * np.pi / 5)
_GRID = np.linspace(-np.pi / 4, np.pi / 4, 257)
_DIFF = _GRID[None, :] - _SHIFTS[:, None]
_WEIGHTS = (1 + 2 * np.cos(_DIFF) + 2 * np.cos(2 * _DIFF)) / 5


def vqe(trials, rng, schedule=TRAINING_SCHEDULE):
    """Return prepared states and the number of training shots **per trial**.

    Each sweep visits the four angles in circuit order. Five sampled energies
    fit the full one-angle dependence. Minimize that noisy interpolant within
    pi/4 of the current angle, without additional circuit evaluations.
    All trials start at zero angles and use the same fixed shot schedule.
    """
    if not isinstance(trials, (int, np.integer)) or trials <= 0:
        raise ValueError("trials must be a positive integer")
    angles = np.zeros((trials, len(PAIRS)))
    cost = 0
    for shots in schedule:
        for j in range(len(PAIRS)):
            probes = np.repeat(angles[:, None, :], len(_SHIFTS), axis=1)
            probes[:, :, j] += _SHIFTS
            energies = measure(ansatz(probes.reshape(-1, len(PAIRS))), shots, rng)
            fitted = energies.reshape(trials, len(_SHIFTS)) @ _WEIGHTS
            angles[:, j] += _GRID[np.argmin(fitted, axis=1)]
            cost += 3 * len(_SHIFTS) * shots
    return ansatz(angles), cost


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    prepared, training = vqe(1000, rng)
    shots = 200_000
    estimates = measure(prepared, shots, rng)
    # Exact diagonalization is an evaluation benchmark only, after training.
    ground = np.linalg.eigvalsh(H)[0]
    print(f"Training shots per trial: {training:,}. Fresh readout: {3 * shots:,}.")
    print(f"Total CNOTs per trial: {(training + 3 * shots) * CNOT_PER_ANSATZ:,}")
    print(f"Mean reported energy: {estimates.mean():.6f}")
    print(f"Fraction within 0.01 of E0: {np.mean(abs(estimates-ground) <= 0.01):.3f}")
