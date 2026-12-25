"""Measured two-layer Hubbard HVA for the half-filled four-site ring.

Each shot uses a new eight-qubit preparation. The three settings measure
D, K_even and K_odd, retaining all correlations within each matching.
The cost of a basis change is separate from the ansatz cost. The exact
ground energy never enters a decision in the optimizer.
"""
import numpy as np

if __package__:
    from . import hubbard_model as model
else:
    import hubbard_model as model


TRAINING_SCHEDULE = (4096, 4096, 8192, 16384, 32768, 65536)
CNOT_PER_ANSATZ = model.REF_CNOT + 2 * (model.D_CNOT + model.K_CNOT)
MAX_READOUT_CNOT = 4 * 2  # two bonds, two spins, two CNOTs per Givens rotation
READOUT_CNOT = 2 * MAX_READOUT_CNOT  # both matchings together, D needs none
INITIAL_U = np.pi * np.array([1/12, 1/3, 1/4, 1/3])

# This three-dimensional subspace is invariant for the *uniform* K and D.
# It is not used to restrict a dimer path or its readout. In the order of
# the three double occupancies, K has off-diagonal entries -2 sqrt(3), -2.
SECTOR = np.column_stack([model.REF * (model.NDOUBLE == j) for j in range(3)])
SECTOR /= np.linalg.norm(SECTOR, axis=0)
_K = SECTOR.T.conj() @ model.K @ SECTOR / 4
_K2 = _K @ _K
_START = SECTOR.T.conj() @ model.REF


def ansatz(angles):
    """State rows for Chapter 6 angles (theta_D1, theta_K1, theta_D2, theta_K2).

    The chronological gates are exp(-i theta_g H_g) for g = D,K,D,K.
    In the subspace reached from REF, K/4 has eigenvalues -1, 0, 1,
    so its exponential is a quadratic polynomial. This shortcut evaluates
    the simulator. The gate count still charges the two full K rotations.
    """
    theta = np.atleast_2d(np.asarray(angles, float))
    if theta.ndim != 2 or theta.shape[1] != 4 or not np.isfinite(theta).all():
        raise ValueError("expected four finite angles per state")
    u = 4 * theta
    psi = _START
    for i in (0, 2):
        psi = psi * np.exp(-1j * u[:, i, None] * np.arange(3))
        b = u[:, i+1, None]
        psi = psi - 1j*np.sin(b)*(psi @ _K.T) + (np.cos(b)-1)*(psi @ _K2.T)
    return psi @ SECTOR.T


def _matching(bonds):
    """Return the readout rotation and bit-string scores for both spins.

    For each spin, the hopping in the (10,01) block is -X except on
    bond (0,3). Its Jordan-Wigner string there sees exactly one spectator
    particle whenever hopping is allowed, changing the sign to +X.
    The two rows (1,1),(-1,1), divided by sqrt(2), distinguish the two
    eigenvalues. Empty and doubly filled bonds have score zero.
    """
    basis = list(model.BASIS)
    rotation = np.eye(len(basis))
    scores = np.zeros(len(basis), dtype=int)
    for p, q in bonds:
        sign = 1 if abs(p-q) == 3 else -1
        for i, pair in enumerate(basis):
            if p in pair and q not in pair:
                j = basis.index(tuple(sorted((set(pair) - {p}) | {q})))
                rotation[[i, j]] = np.array([[1, 1], [-1, 1]]) @ rotation[[i, j]] / np.sqrt(2)
                scores[i] += sign
                scores[j] -= sign
    return np.kron(rotation, rotation), np.add.outer(scores, scores).ravel()


# One setting is one measurement of the whole register. Group only *after*
# diagonalizing all four hopping terms in a matching simultaneously.
SETTINGS = ((np.eye(36), 4 * np.asarray(model.NDOUBLE)),
            _matching(((0, 1), (2, 3))), _matching(((1, 2), (0, 3))))


def measure(states, shots, rng):
    """Estimate one energy per normalized 36-component row, with shots per setting."""
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots <= 0:
        raise ValueError("shots per setting must be a positive integer")
    psi = np.atleast_2d(np.asarray(states))
    if psi.ndim != 2 or psi.shape[1] != 36:
        raise ValueError("expected 36 amplitudes per state")
    if not np.allclose(np.sum(abs(psi)**2, axis=1), 1., atol=1e-9, rtol=0):
        raise ValueError("states must be normalized")
    total = np.zeros(len(psi))
    for i, (rotation, scores) in enumerate(SETTINGS):
        amplitudes = psi if i == 0 else psi @ rotation.T
        probabilities = abs(amplitudes)**2
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        total += rng.multinomial(shots, probabilities) @ scores
    return total / shots


# In u = 4 theta each generator has eigenvalue differences 0, +/-1,
# +/-2 on the reachable subspace. Interpolate the degree-two energy
# from five samples. Use a local grid to limit large noisy updates.
_SHIFTS = 2 * np.pi * np.arange(5) / 5
_GRID = np.linspace(-np.pi/2, np.pi/2, 513)
_DELTA = _GRID[None, :] - _SHIFTS[:, None]
_WEIGHTS = (1 + 2*np.cos(_DELTA) + 2*np.cos(2*_DELTA)) / 5


def vqe(trials, rng, schedule=TRAINING_SCHEDULE):
    """Return trained states and training preparations per trial.

    Start with a two-step first-order linear interaction ramp of step
    duration pi/12. Its midpoint interaction fractions are 1/4 and 3/4.
    A sweep measures five shifts of each of four coordinates in order,
    at three settings per energy, for 60*shots preparations. Always
    measure the final states afresh. No optimization shots are reused.
    """
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials must be a positive integer")
    u = np.tile(INITIAL_U, (trials, 1))
    cost = 0
    for shots in schedule:
        for j in range(4):
            probes = np.repeat(u[:, None, :], len(_SHIFTS), axis=1)
            probes[:, :, j] += _SHIFTS
            states = ansatz(probes.reshape(-1, 4) / 4)
            values = measure(states, shots, rng).reshape(trials, len(_SHIFTS))
            u[:, j] += _GRID[np.argmin(values @ _WEIGHTS, axis=1)]
            cost += 3 * len(_SHIFTS) * shots
    return ansatz(u / 4), cost


if __name__ == "__main__":
    streams = np.random.SeedSequence(20261224).spawn(7)
    states, training = vqe(1000, np.random.default_rng(streams[5]))
    readout = 200_000
    estimates = measure(states, readout, np.random.default_rng(streams[6]))
    reference = np.linalg.eigvalsh(model.H)[0]
    energy = np.einsum("bi,bi->b", states.conj(), states @ model.H.T).real
    print(f"Training preparations {training:,}, fresh readout {3*readout:,}")
    print(f"CNOTs {(training + 3*readout)*CNOT_PER_ANSATZ + (training//3 + readout)*READOUT_CNOT:,}")
    print(f"Mean energy excess before readout {energy.mean()-reference:.7f}")
    print(f"Hit fraction {np.mean(abs(estimates-reference) <= .01):.4f}")
