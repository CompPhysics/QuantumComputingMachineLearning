"""Input checks shared by the small dense Chapter 7 simulators."""
import numpy as np


def count(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def hermitian(H):
    H = np.asarray(H)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0 or not np.all(np.isfinite(H)):
        raise ValueError("H must be a finite, nonempty square matrix")
    if not np.allclose(H, H.conj().T, atol=1e-12, rtol=1e-12):
        raise ValueError("H must be Hermitian")
    return H


def state(psi, dimension):
    psi = np.asarray(psi, dtype=complex)
    if psi.shape != (dimension,) or not np.all(np.isfinite(psi)):
        raise ValueError("state has wrong dimension or nonfinite entries")
    if not np.isclose(np.vdot(psi, psi).real, 1, atol=1e-10, rtol=1e-10):
        raise ValueError("state must be normalized")
    return psi
