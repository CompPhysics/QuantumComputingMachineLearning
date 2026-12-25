"""A measured one-layer Hamiltonian-variational ansatz for the Lipkin model.

Four doublets, eps=2, V=-1/3, W=-1/4, as in Chapters 3, 5 and 6.
The simulator stores all sixteen amplitudes. A single shot is one fresh
four-qubit circuit. Use measure() again after optimization to pay for an
independent estimate. No target energy is supplied to the optimizer.
"""
import numpy as np

if __package__:
    from .lipkin_dynamics import REF
else:
    from lipkin_dynamics import REF


CNOT_PER_ANSATZ = 2 * 6 * 2  # six XX and six YY rotations, two CNOTs each
TRAINING_SCHEDULE = (256, 1024, 4096)  # shots per basis per training energy, by sweep

# In each measurement basis one bit string gives four signs s_i, with
# sum M. The six simultaneous products sum to (M^2 - 4) / 2.
_SIGNS = 1 - 2 * ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1)
_TOTAL = _SIGNS.sum(axis=1)
_PAIRS = (_TOTAL**2 - 4) // 2
_X_SCORE = -7 / 24 * _PAIRS
_Y_SCORE = _PAIRS / 24
_Z_SCORE = -_TOTAL

# Measurement basis changes: H on each wire for X; S^dagger then H for Y.
_HAD = np.array([[1, 1], [1, -1]])
_TO_X = np.kron(np.kron(_HAD, _HAD), np.kron(_HAD, _HAD)) / 4
_TO_Y = _TO_X * ((-1j)**((4 - _TOTAL) // 2))


def ansatz(angles):
    """Return one state per row for Chapter 6 angles (theta_X, theta_Y, theta_Z).

    Starting in |0000>, apply exp(-i theta_g H_g) for XX, YY and then Z.
    The basis changes used to propagate amplitudes are simulator operations.
    Each physical pair rotation is compiled as a two-CNOT Pauli ladder.
    """
    t = np.atleast_2d(np.asarray(angles, dtype=float))
    if t.ndim != 2 or t.shape[1] != 3 or not np.all(np.isfinite(t)):
        raise ValueError("Expected three finite angles per trial")
    # Row vectors: the forward basis change uses B.T, the inverse B.conj().
    psi = (_TO_X @ REF) * np.exp(-1j * t[:, 0, None] * _X_SCORE)
    psi = (psi @ _TO_X.conj()) @ _TO_Y.T
    psi *= np.exp(-1j * t[:, 1, None] * _Y_SCORE)
    return (psi @ _TO_Y.conj()) * np.exp(-1j * t[:, 2, None] * _Z_SCORE)


def measure(states, shots, rng):
    """Sum three independently sampled means, with 'shots' per Z, X, Y setting.

    Input shape is (trials, 16) or (16,). The output has shape (trials,).
    Drawing a multinomial histogram of whole bit strings retains covariance
    among the terms of each commuting group, even for complex states.
    """
    if not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer per basis")
    psi = np.atleast_2d(np.asarray(states))
    if psi.ndim != 2 or psi.shape[1] != 16:
        raise ValueError("Expected sixteen amplitudes per trial")
    if not np.allclose(np.sum(abs(psi)**2, axis=1), 1., atol=1e-9, rtol=0):
        raise ValueError("Each state must be normalized")
    total = np.zeros(len(psi))
    for amps, score in ((psi, _Z_SCORE), (psi @ _TO_X.T, _X_SCORE),
                        (psi @ _TO_Y.T, _Y_SCORE)):
        probabilities = abs(amps)**2
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        total += rng.multinomial(shots, probabilities) @ score
    return total / shots


# Optimize in periodic coordinates u = _SCALE * theta. The XX and YY
# generators in these coordinates have eigenvalues -1, 0, 3. Their
# differences give energy harmonics up to order four. For the final Z
# rotation only changes by zero or two excitations occur in H, so its
# energy has degree one in u_Z = 4 theta_Z.
_SCALE = np.array([-7 / 12, 1 / 12, 4.])


def _fit_grid(degree, radius, points):
    """Fourier interpolation matrix from 2m+1 uniform samples to a local grid."""
    n = 2 * degree + 1
    shifts = 2 * np.pi * np.arange(n) / n
    grid = np.linspace(-radius, radius, points)
    delta = grid[None, :] - shifts[:, None]
    weights = (1 + 2 * sum(np.cos(k * delta) for k in range(1, degree + 1))) / n
    return shifts, grid, weights


_TRANSVERSE = _fit_grid(4, np.pi / 8, 257)
_SETTINGS = (_TRANSVERSE, _TRANSVERSE, _fit_grid(1, np.pi / 2, 513))


def vqe(trials, rng, schedule=TRAINING_SCHEDULE):
    """Return (states, training preparations per trial), excluding final readout.

    Initialize u_Z at -pi/2 so the final phase turns the imaginary
    first-order double-flip amplitude into a real relative amplitude.
    Each sweep fits the three coordinates in order using 9, 9 and 3
    measured energies. Selecting among the interpolated values costs no
    more shots. Each sweep costs 3*(9+9+3)*shots preparations.
    """
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    u = np.zeros((trials, 3))
    u[:, 2] = -np.pi / 2
    cost = 0
    for shots in schedule:
        for j, (shifts, grid, weights) in enumerate(_SETTINGS):
            probes = np.repeat(u[:, None, :], len(shifts), axis=1)
            probes[:, :, j] += shifts
            states = ansatz(probes.reshape(-1, 3) / _SCALE)
            measured = measure(states, shots, rng)
            fitted = measured.reshape(trials, len(shifts)) @ weights
            u[:, j] += grid[np.argmin(fitted, axis=1)]
            cost += 3 * len(shifts) * shots
    return ansatz(u / _SCALE), cost


if __name__ == "__main__":
    from lipkin_dynamics import H
    streams = np.random.SeedSequence(2026).spawn(2)
    prepared, training = vqe(1000, np.random.default_rng(streams[0]))
    shots = 200_000
    estimates = measure(prepared, shots, np.random.default_rng(streams[1]))
    # The exact energy enters only after trials have finished.
    ground = np.linalg.eigvalsh(H)[0]
    print(f"Training shots per trial: {training:,}. Fresh readout: {3*shots:,}.")
    print(f"Total CNOTs per trial: {(training + 3*shots)*CNOT_PER_ANSATZ:,}")
    print(f"Mean reported energy: {estimates.mean():.6f}")
    print(f"Fraction within 0.01 of E0: {np.mean(abs(estimates-ground) <= .01):.3f}")
