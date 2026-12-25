"""Four-doublet Lipkin dynamics for the common energy experiment, Chapters 4–7.

The convention is |0> = lower level, qubit 0 on the left.  The full
16-dimensional register is retained, including during the two-to-four
growth. Exact evolution under the static Hamiltonian or the uniform ramp
preserves total spin and parity. The growth path and individual bond
matchings preserve parity but can leave the symmetric spin sector.
SYMMETRIC is for diagnostics only. No state is projected or postselected.
"""
import numpy as np

EPS, V, W = 2., -1/3, -1/4
CX, CY = (V + W)/2, (W - V)/2
REF = np.eye(16)[0]                        # |0000>
_INDEX = np.arange(16)
_BITS = (_INDEX[:, None] >> np.arange(3, -1, -1)) & 1
_WEIGHT = _BITS.sum(axis=1)
_FIELD = EPS * (_WEIGHT - 2)               # epsilon J_z
SYMMETRIC = np.column_stack([(_WEIGHT == k) / np.sqrt(np.sum(_WEIGHT == k))
                             for k in (0, 2, 4)])
_MATCHINGS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))

# Use exactly the pairing benchmark's unmerged compilation. Ten bonds
# per step cost three CNOTs each without control. Under control, each
# XX or YY costs four, and each Rz in the two field half-layers costs two.
RAMP_CNOT = 10 * 3
CONTROLLED_CNOT = 10 * 2 * 4 + 2 * 4 * 2
SEED_CNOT = 1


def _bond(p, q):
    """Encode CX X_p X_q + CY Y_p Y_q by its one nonzero entry per column.

    Equal bits (00 <-> 11) have matrix element V, opposite bits
    (01 <-> 10) have matrix element W. The spectator bits are unchanged.
    """
    flipped = _INDEX ^ ((8 >> p) | (8 >> q))
    strength = np.where(_BITS[:, p] == _BITS[:, q], V, W)
    return flipped, strength


_BONDS = {pair: _bond(*pair) for matching in _MATCHINGS for pair in matching}
H = np.diag(_FIELD)
for _flipped, _strength in _BONDS.values():
    H[_flipped, _INDEX] += _strength


def _gate(pair, duration):
    """Exact exponential of one bond, acting on all spectator configurations."""
    flipped, strength = _BONDS[pair]
    angle = duration * strength
    gate = np.diag(np.cos(angle)).astype(complex)
    gate[flipped, _INDEX] = -1j * np.sin(angle)
    return gate


def _strang(dt, old, new):
    """Scale bond 01 by old and all other bonds by new, keeping the field."""
    half = dt / 2
    D = np.diag(np.exp(-1j * half * _FIELD))
    A = _gate((0, 1), half * old) @ _gate((2, 3), half * new)
    B = _gate((0, 2), half * new) @ _gate((1, 3), half * new)
    C = _gate((0, 3), dt * new) @ _gate((1, 2), dt * new)
    return D @ A @ B @ C @ B @ A @ D


def step(dt):
    """Second-order step for the final Hamiltonian. step(-dt) is its adjoint."""
    return _strang(dt, 1., 1.)


def seed():
    """Prepare the two-doublet ground state on qubits 0,1 with 2,3 empty.

    The even two-doublet Hamiltonian is [[-EPS, V], [V, EPS]].
    Apply Ry(2 theta) to qubit 0 of REF, then CNOT(0,1). The resulting
    energy of the old block is -sqrt(EPS**2 + V**2), below both odd levels.
    """
    theta = np.arctan2(-V, EPS) / 2
    psi = np.cos(theta) * REF
    psi[0b1100] = np.sin(theta)
    return psi


def _prepare(T, steps, keep_old):
    if not np.isfinite(T) or T <= 0:
        raise ValueError("T must be finite and positive")
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    psi = seed() if keep_old else REF.copy()
    dt = T / steps
    for k in range(steps):
        s = np.sin(np.pi * (k + .5) / (2 * steps))**2
        psi = _strang(dt, 1. if keep_old else s, s) @ psi
    return psi


def ramp(T=5., steps=40):
    """Switch on all six bonds with s(t) = sin²(pi t/2T) at the midpoints."""
    return _prepare(T, steps, keep_old=False)


def growth(T=5., steps=40):
    """Start with seed(), retain bond 01 and switch on the five other bonds.

    New doublets have their full level splitting from the start. During
    growth the Hamiltonian itself breaks permutation symmetry, even with
    exact evolution. Charge one seed CNOT in addition to all steps.
    """
    return _prepare(T, steps, keep_old=True)


def leakage(psi):
    """Weight outside the even symmetric subspace, for a state or rows of states."""
    psi = np.asarray(psi)
    residual = psi - (psi @ SYMMETRIC) @ SYMMETRIC.T
    return np.sum(np.abs(residual)**2, axis=-1)


if __name__ == "__main__":
    values, vectors = np.linalg.eigh(H)
    print("Even J=2 block")
    print(SYMMETRIC.T @ H @ SYMMETRIC)
    print(f"Ground energy {values[0]:.10f}, initial weight {abs(vectors[0, 0])**2:.10f}")
    print("Path     T   steps  infidelity     energy excess  outside even J=2")
    for prepare in (ramp, growth):
        for t in (5, 10):
            state = prepare(t, 40)
            infidelity = 1 - abs(np.vdot(vectors[:, 0], state))**2
            excess = np.vdot(state, H @ state).real - values[0]
            print(f"{prepare.__name__:7s} {t:2d}   40    {infidelity:.7e}  "
                  f"{excess:.7e}  {leakage(state):.7e}")
