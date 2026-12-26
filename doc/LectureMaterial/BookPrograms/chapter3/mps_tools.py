"""Section 3.9. Schmidt truncation, MPS canonical form and coherent preparation.

An open-boundary MPS is a list of arrays A[left, physical, right]. Site 0
is the most significant digit of the basis index. All sites have dimension
d. The routines accept real and complex coefficients and use only NumPy.

The dense vectors and unitary matrices here are teaching tools for small
instances. A variational MPS calculation can avoid the dense state vector.
"""
import numpy as np


def _positive_integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x > 0


def _state(psi, d):
    """Check a dense state, normalize it and infer L from its length d**L."""
    if not _positive_integer(d) or d < 2:
        raise ValueError("d must be an integer of at least two")
    x = np.asarray(psi)
    if x.ndim != 1 or x.size < d:
        raise ValueError("Expected a vector on at least one site")
    n, L = x.size, 0
    while n % d == 0:
        n //= d
        L += 1
    if n != 1:
        raise ValueError("The vector length must be a power of d")
    x = x.astype(np.result_type(x.dtype, float), copy=False)
    norm = np.linalg.norm(x)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Expected a finite nonzero state")
    return x / norm, L


def _cores(cores):
    """Check the two boundary bonds, matching inner bonds and site dimensions."""
    tensors = [np.asarray(a) for a in cores]
    if not tensors or any(a.ndim != 3 or not a.size for a in tensors):
        raise ValueError("Expected a nonempty list of three-index site tensors")
    d = tensors[0].shape[1]
    if d < 2 or any(a.shape[1] != d for a in tensors):
        raise ValueError("The same site dimension d >= 2 is required throughout")
    if tensors[0].shape[0] != 1 or tensors[-1].shape[2] != 1:
        raise ValueError("The exterior bonds must have dimension one")
    if any(a.shape[2] != b.shape[0] for a, b in zip(tensors, tensors[1:])):
        raise ValueError("Adjacent virtual dimensions do not match")
    if any(not np.isfinite(a).all() for a in tensors):
        raise ValueError("Site tensors must be finite")
    return tensors


def schmidt_weights(psi, d, cut):
    """Descending probabilities s**2 for the cut after the first 'cut' sites."""
    x, L = _state(psi, d)
    if not _positive_integer(cut) or cut >= L:
        raise ValueError("Use a cut between sites, 1 <= cut < L")
    s = np.linalg.svd(x.reshape(int(d)**int(cut), -1), compute_uv=False)
    return s**2


def from_vector(psi, d, chi):
    """Compress a known state by successive SVDs with bond cap chi.

    Return a normalized MPS and the absolute squared norm discarded at
    each split. Start from a unit vector. Delay renormalization until the
    end, so the mutually orthogonal discarded pieces have total squared
    norm sum(losses) = 1 - |<psi_normalized|psi_MPS>|**2. This identity
    refers to this single compression pass, not a sequence of DMRG sweeps.
    SVD alone need not preserve a chosen symmetry at a degeneracy.
    """
    if not _positive_integer(chi):
        raise ValueError("chi must be a positive integer")
    remainder, L = _state(psi, d)
    tensors, losses = [], []
    left = 1
    for _ in range(L - 1):
        u, s, vh = np.linalg.svd(remainder.reshape(left * d, -1),
                                 full_matrices=False)
        keep = min(chi, len(s))
        tensors.append(u[:, :keep].reshape(left, d, keep))
        losses.append(float(s[keep:] @ s[keep:]))
        remainder = s[:keep, None] * vh[:keep, :]
        left = keep
    # All preceding tensors are left isometries.
    tensors.append(remainder.reshape(left, d, 1) / np.linalg.norm(remainder))
    return tensors, losses


def to_vector(cores):
    """Contract the bonds to obtain all d**L amplitudes, preserving the norm."""
    tensors = _cores(cores)
    x = tensors[0][0]
    for a in tensors[1:]:
        x = np.tensordot(x, a, axes=(-1, 0)).reshape(-1, a.shape[2])
    return x[:, 0]


def right_canonical(cores):
    """Return a normalized copy with orthonormal rows A[left,(site,right)]."""
    tensors = _cores(cores)
    dtype = np.result_type(float, *[a.dtype for a in tensors])
    tensors = [a.astype(dtype, copy=True) for a in tensors]
    for j in range(len(tensors) - 1, 0, -1):
        left, d, right = tensors[j].shape
        matrix = tensors[j].reshape(left, d * right)
        # M^dagger = QR, hence M = R^dagger Q^dagger. Move R^dagger left.
        q, r = np.linalg.qr(matrix.conj().T, mode="reduced")
        tensors[j] = q.conj().T.reshape(-1, d, right)
        tensors[j - 1] = tensors[j - 1] @ r.conj().T
    norm = np.linalg.norm(tensors[0])
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Cannot normalize a zero or nonfinite MPS")
    tensors[0] /= norm
    return tensors


def _register_size(n):
    """Dimension of the smallest qubit register with space for n labels."""
    return 1 << (int(n) - 1).bit_length()


def unitaries(cores):
    """Complete the sequential MPS isometries to dense unitary gates.

    Each gate acts on a fresh physical register followed by a persistent
    virtual register. Their dimensions E and D round d and the largest
    bond up to powers of two. For right-canonical tensors the map

        |0>|a> -> sum_{s,b} A[a,s,b] |s>|b>

    fixes the first 'left' columns of U, namely U[s*D+b, a] = A[a,s,b].
    Use QR to supply the remaining columns. Retain the prescribed columns
    themselves, since QR may change their phases. A dense gate describes
    the ideal transformation before synthesis into elementary gates.
    """
    tensors = _cores(cores)
    D = _register_size(max(a.shape[2] for a in tensors))
    E = _register_size(tensors[0].shape[1])
    gates = []
    for a in right_canonical(tensors):
        left, d, right = a.shape
        v = np.zeros((E, D, left), dtype=a.dtype)
        v[:d, :right, :] = a.transpose(1, 2, 0)
        v = v.reshape(E * D, left)
        u, _ = np.linalg.qr(v, mode="complete")
        u[:, :left] = v
        gates.append(u)
    return gates


def sequential(cores):
    """Simulate preparation and return (physical vector at bond zero, leakage).

    The virtual register starts in zero. Append one fresh site per step,
    retaining every earlier site coherently. The right boundary has a
    single allowed bond label, so the final bond should return to zero.
    The leakage is the probability of finding any other final bond label.
    """
    tensors = _cores(cores)
    d = tensors[0].shape[1]
    E = _register_size(d)
    gates = unitaries(tensors)
    D = gates[0].shape[0] // E
    state = np.zeros((1, D), dtype=gates[0].dtype)
    state[0, 0] = 1
    for u in gates:
        # One row per previously emitted string. Each row stores amplitudes
        # in ket order, so applying U to its column uses U.T on the right.
        fresh = np.zeros((len(state), E * D), dtype=state.dtype)
        fresh[:, :D] = state
        out = (fresh @ u.T).reshape(-1, E, D)
        # Padded physical labels are unreachable on the allowed inputs.
        if np.linalg.norm(out[:, d:, :]) > 1e-10:
            raise ArithmeticError("Leakage into an unused physical label")
        state = out[:, :d, :].reshape(-1, D)
    leakage = float(np.linalg.norm(state[:, 1:])**2)
    return state[:, 0].copy(), leakage
