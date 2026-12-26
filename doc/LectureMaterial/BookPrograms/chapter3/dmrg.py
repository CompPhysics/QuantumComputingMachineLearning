"""Two-site finite-system DMRG for Section 3.9, using only NumPy.

Open virtual boundaries are used for every MPS, even for a ring Hamiltonian.
A state tensor has indices (left, site, right), an operator tensor has
(left, right, output, input). Left and right environments have indices
(bra bond, operator bond, ket bond). No target vector or exact energy is
used by solve(). Dense diagonalization is local to the two-site window.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    cores: list
    bonds: list                  # prefix charge labels, including the two ends
    energies: list               # normalized MPO expectation after each round trip
    discarded: list              # largest local discarded weight in that trip
    converged: bool              # energy change test only

    @property
    def energy(self):
        return self.energies[-1]


def left_step(left, A, W):
    """Extend the contracted prefix by one site."""
    return np.einsum('ipj,isk,pqst,jtl->kql', left, A.conj(), W, A, optimize=True)


def right_step(right, A, W):
    """Extend the contracted suffix by one site."""
    return np.einsum('kql,isk,pqst,jtl->ipj', right, A.conj(), W, A, optimize=True)


def expectation(cores, mpo):
    """Rayleigh quotient for an MPS of arbitrary nonzero norm."""
    if len(cores) != len(mpo) or not cores:
        raise ValueError("Need one MPO tensor per site")
    left, norm = np.ones((1, 1, 1)), np.ones((1, 1))
    for A, W in zip(cores, mpo):
        left = left_step(left, A, W)
        norm = np.einsum('ij,isk,jsl->kl', norm, A.conj(), A, optimize=True)
    if norm[0, 0].real <= 0:
        raise ValueError("The MPS has zero norm")
    return float((left.item() / norm.item()).real)


def _reduce(q, modulus):
    """Leave additive charges intact, reduce cyclic charges such as parity."""
    q = q.copy()
    cyclic = modulus > 0
    q[..., cyclic] %= modulus[cyclic]
    return q


def _blocks(left_q, right_q, model):
    """Allowed rows (a,s) and columns (t,b) with a common middle charge."""
    q = model.charges
    n = len(model.mod)
    rows = _reduce(left_q[:, None, :] + q[None, :, :], model.mod).reshape(-1, n)
    cols = _reduce(right_q[None, :, :] - q[:, None, :], model.mod).reshape(-1, n)
    for charge in np.unique(rows, axis=0):
        r = np.flatnonzero((rows == charge).all(axis=1))
        c = np.flatnonzero((cols == charge).all(axis=1))
        if c.size:
            yield charge, r, c


def _ground_pair(left, W, V, right, blocks):
    """Project onto allowed two-site configurations before diagonalizing.

    The shared MPO channel p gives H_eff = sum_p A_p (x) B_p.
    Row/column indices here already include the outer MPS bonds.
    """
    m = left.shape[0] * W.shape[2]
    n = V.shape[2] * right.shape[0]
    A = np.einsum('iaj,apst->isjtp', left, W).reshape(m, m, -1)
    B = np.einsum('pqst,kql->sktlp', V, right).reshape(n, n, -1)
    r = np.concatenate([np.repeat(rows, len(cols)) for _, rows, cols in blocks])
    c = np.concatenate([np.tile(cols, len(rows)) for _, rows, cols in blocks])
    # Limit dense work to teaching sizes. For larger bonds use a Krylov
    # eigensolver with the matrix-free action sum_p A_p @ theta @ B_p.T.
    if r.size > 2048:
        raise ValueError("Local space exceeds 2048 states. Use a smaller chi or a matrix-free solver.")
    h = np.zeros((r.size, r.size), dtype=np.result_type(A, B))
    for p in range(A.shape[-1]):
        h += A[:, :, p][np.ix_(r, r)] * B[:, :, p][np.ix_(c, c)]
    if not np.allclose(h, h.conj().T, atol=2.e-11):
        raise ValueError("Effective Hamiltonian is not Hermitian")
    _, vectors = np.linalg.eigh(h)
    theta = np.zeros((m, n), dtype=h.dtype)
    theta[r, c] = vectors[:, 0]
    return theta


def _split(theta, blocks, chi, d, forward):
    """Block SVD. Keep chi singular values in total, not chi per sector."""
    factors = []
    for q, r, c in blocks:
        u, s, vh = np.linalg.svd(theta[np.ix_(r, c)], full_matrices=False)
        for k, value in enumerate(s):
            factors.append((value, q, r, c, u[:, k], vh[k]))
    # Use charge order to break numerical ties such as a spin multiplet.
    factors.sort(key=lambda entry: -round(float(entry[0]), 13))
    # Exclude null directions before applying the cap even if rounding
    # puts them in the same tie group as a very small nonzero value.
    live = [f for f in factors if f[0] > 1.e-14]
    kept = live[:chi]
    rank = len(kept)
    loss = sum(f[0]**2 for f in live[chi:]) + sum(f[0]**2 for f in factors if f[0] <= 1.e-14)
    norm = np.sqrt(sum(f[0]**2 for f in kept))
    a = np.zeros((theta.shape[0], rank), dtype=theta.dtype)
    b = np.zeros((rank, theta.shape[1]), dtype=theta.dtype)
    for k, (s, q, r, c, u, v) in enumerate(kept):
        a[r, k] = u if forward else u * (s / norm)
        b[k, c] = v * (s / norm) if forward else v
    charges = np.stack([f[1] for f in kept])
    return a.reshape(-1, d, rank), b.reshape(rank, d, -1), charges, float(loss)


def solve(model, chi, sweeps=8, tol=1.e-11, start=None):
    """Optimize neighboring sites, then retrace the chain. Return the last MPS.

    One sweep means both directions. tol=0 requests a fixed number of
    sweeps. Energy stability at fixed chi is not a ground-state certificate.
    start is a product configuration in the target sector.
    """
    for value in (chi, sweeps):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
            raise ValueError("chi and sweeps must be positive integers")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    L, d, W = model.L, model.d, model.mpo
    x = np.asarray(model.start if start is None else start)
    if (L < 2 or x.shape != (L,) or x.dtype.kind not in "iu"
            or np.any(x < 0) or np.any(x >= d)):
        raise ValueError("Need one valid physical index per site and at least two sites")
    cores = [np.eye(d)[i].reshape(1, d, 1) for i in x]
    bonds = [np.zeros_like(model.target)[None, :]]
    for s in x:
        bonds.append(_reduce(bonds[-1] + model.charges[s], model.mod))
    if not np.array_equal(bonds[-1][0], model.target):
        raise ValueError("Start outside the selected symmetry sector")

    # Cache the exterior of each window. Only the newly crossed site
    # needs to be absorbed after a step. The untouched side is still valid.
    left, right = [None] * (L + 1), [None] * (L + 1)
    left[0] = right[L] = np.ones((1, 1, 1))
    for i in range(L - 1, 1, -1):
        right[i] = right_step(right[i+1], cores[i], W[i])
    result = Result(cores, bonds, [], [], False)
    for _ in range(sweeps):
        largest = 0.
        for forward in (True, False):
            for i in (range(L-1) if forward else range(L-2, -1, -1)):
                blocks = list(_blocks(bonds[i], bonds[i+2], model))
                theta = _ground_pair(left[i], W[i], W[i+1], right[i+2], blocks)
                cores[i], cores[i+1], bonds[i+1], loss = _split(
                    theta, blocks, chi, d, forward)
                largest = max(largest, loss)
                if forward:
                    left[i+1] = left_step(left[i], cores[i], W[i])
                else:
                    right[i+1] = right_step(right[i+2], cores[i+1], W[i+1])
        result.energies.append(expectation(cores, W))
        result.discarded.append(largest)
        if len(result.energies) >= 2 and abs(np.diff(result.energies[-2:])[0]) < tol:
            result.converged = True
            break
    return result
