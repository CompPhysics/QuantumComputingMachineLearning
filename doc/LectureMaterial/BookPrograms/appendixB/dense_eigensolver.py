"""Appendix B, Sec. B.5: what "exact diagonalization" does to a dense
Hermitian matrix -- Householder reduction to tridiagonal form followed by
QL iterations with implicit shifts, the two steps behind numpy.linalg.eigh.

    householder_tridiagonalize(A)   Q^T A Q = T (diagonal d, off-diagonal e),
                                    n - 2 reflectors, Eqs. (B.reflector)-(B.ranktwo)
    tridiagonal_ql(d, e, Z)         eigenvalues (and vectors) of T by plane rotations
    eigh_dense(A)                   the two together, eigenvalues in ascending order

Checked against numpy.linalg.eigh on the seniority-zero pairing Hamiltonian
(dimensions 70 and 252); then the n^3 scaling of the time and the n^2 scaling
of the memory of a dense diagonalization (Table B.dense), with numerical
checks of Weyl's inequality, Cauchy interlacing and the residual bound.
NumPy only; about five seconds.
"""
import sys, time, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

from math import comb
import numpy as np
from models import PairingModel


def householder_tridiagonalize(A):
    """Reduce a real symmetric matrix to tridiagonal form by n - 2 Householder
    reflections S_k = I - 2 v v^T.  Returns the diagonal d, the off-diagonal e
    and the orthogonal Q = S_0 S_1 ... with Q^T A Q = T."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    Q = np.eye(n)
    for k in range(n - 2):
        x = A[k + 1:, k]
        alpha = -np.copysign(np.linalg.norm(x), x[0])     # sign chosen to avoid cancellation
        if alpha == 0.0:
            continue                                      # column is already in tridiagonal form
        v = x.copy()
        v[0] -= alpha
        v /= np.linalg.norm(v)
        sub = A[k + 1:, k + 1:]
        p = sub @ v
        q = p - (v @ p) * v
        sub -= 2 * (np.outer(v, q) + np.outer(q, v))      # S A S as a rank-two update
        A[k + 1:, k] = 0.0; A[k, k + 1:] = 0.0
        A[k + 1, k] = A[k, k + 1] = alpha
        Q[:, k + 1:] -= 2 * np.outer(Q[:, k + 1:] @ v, v)
    return np.diag(A).copy(), np.diag(A, 1).copy(), Q


def tridiagonal_ql(d, e, Z=None, max_sweeps=60):
    """QL iterations with implicit Wilkinson shifts for the symmetric
    tridiagonal matrix with diagonal d and off-diagonal e (e[i] couples i and
    i+1).  If Z is given its columns are rotated along, so that Z = Q on input
    gives the eigenvectors of the original matrix on output."""
    d = np.array(d, dtype=float)
    n = len(d)
    e = np.append(np.array(e, dtype=float), 0.0)
    eps = np.finfo(float).eps
    for l in range(n):
        for sweep in range(max_sweeps):
            m = l
            while m < n - 1 and abs(e[m]) > eps * (abs(d[m]) + abs(d[m + 1])):
                m += 1                                    # look for a negligible off-diagonal element
            if m == l:
                break                                     # d[l] is an eigenvalue
            g = (d[l + 1] - d[l]) / (2 * e[l])
            r = np.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + np.copysign(r, g))      # d[m] - shift
            s = c = 1.0
            p = 0.0
            deflated = False
            for i in range(m - 1, l - 1, -1):             # one plane rotation per row
                f, b = s * e[i], c * e[i]
                r = np.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    deflated = True
                    break
                s, c = f / r, g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                if Z is not None:
                    zi = Z[:, i].copy()
                    Z[:, i] = c * zi - s * Z[:, i + 1]
                    Z[:, i + 1] = s * zi + c * Z[:, i + 1]
            if not deflated:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
        else:
            raise RuntimeError("no convergence of the QL iteration")
    return d


def eigh_dense(A, vectors=True):
    """Eigenvalues (ascending) and eigenvectors of a real symmetric matrix."""
    d, e, Q = householder_tridiagonalize(A)
    w = tridiagonal_ql(d, e, Q if vectors else None)
    order = np.argsort(w)
    return (w[order], Q[:, order]) if vectors else w[order]


if __name__ == "__main__":
    np.set_printoptions(precision=8, suppress=True)

    print("=== A 4 x 4 example: one reflector at a time")
    A = np.array([[4.0, 1.0, -2.0, 2.0], [1.0, 2.0, 0.0, 1.0], [-2.0, 0.0, 3.0, -2.0], [2.0, 1.0, -2.0, -1.0]])
    d, e, Q = householder_tridiagonalize(A)
    print("diagonal    ", d, "\noff-diagonal", e)
    T = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    assert np.allclose(Q.T @ A @ Q, T) and np.allclose(Q.T @ Q, np.eye(4))
    print("eigenvalues ", eigh_dense(A, vectors=False), " numpy:", np.linalg.eigvalsh(A))
    print("trace and determinant are invariant:", np.trace(A), np.trace(T), round(np.linalg.det(A), 8), round(np.linalg.det(T), 8))

    print("\n=== The seniority-zero pairing Hamiltonian, xi = 1, g = 1, against numpy.linalg.eigh")
    print(f"{'levels':>6} {'pairs':>6} {'dim':>5} {'E_0':>14} {'max |dE|':>10} {'|Z^T Z - I|':>12} {'|A Z - Z E|':>12} {'seconds':>8}")
    for L, n_pairs in ((4, 2), (8, 4), (10, 5)):
        _, H = PairingModel(L, g=1.0).seniority_zero_matrix(n_pairs)
        t0 = time.perf_counter()
        w, Z = eigh_dense(H)
        dt = time.perf_counter() - t0
        ref = np.linalg.eigvalsh(H)
        print(f"{L:6d} {n_pairs:6d} {len(w):5d} {w[0]:14.10f} {np.abs(w - ref).max():10.1e} "
              f"{np.abs(Z.T @ Z - np.eye(len(w))).max():12.1e} {np.abs(H @ Z - Z * w).max():12.1e} {dt:8.2f}")
        assert np.allclose(w, ref, atol=1e-10) and np.abs(H @ Z - Z * w).max() < 1e-10
    _, H = PairingModel(8, g=1.0).seniority_zero_matrix(4)
    d, e, _ = householder_tridiagonalize(H)
    print(f"dimension 70: {np.count_nonzero(np.abs(np.triu(H, 1)) > 0)} non-zero elements above the diagonal "
          f"before the reduction, {np.count_nonzero(np.abs(e) > 1e-14)} after")

    print("\n=== Two theorems on Hermitian eigenvalues, checked on the pairing matrix of dimension 70")
    rng = np.random.default_rng(7)
    w0 = np.linalg.eigvalsh(H)
    print("Weyl, Eq. (B.weyl): max_k |lambda_k(H + E) - lambda_k(H)| <= ||E||_2")
    for size in (1e-3, 1e-1, 1.0):
        Ep = rng.normal(size=H.shape); Ep = Ep + Ep.T
        Ep *= size / np.linalg.norm(Ep, 2)
        shift = np.abs(np.linalg.eigvalsh(H + Ep) - w0).max()
        print(f"   ||E||_2 = {size:6.3f}: largest shift of an eigenvalue {shift:.5f}")
        assert shift <= size + 1e-12
    print("Cauchy interlacing, Eq. (B.interlacing): the leading d x d blocks (truncated bases)")
    previous = None
    for dsub in range(1, 71):
        wd = np.linalg.eigvalsh(H[:dsub, :dsub])
        if previous is not None:                      # E_k^(d+1) <= E_k^(d) <= E_{k+1}^(d+1)
            assert (wd[:-1] <= previous + 1e-12).all() and (previous <= wd[1:] + 1e-12).all()
        previous = wd
        if dsub in (1, 5, 20, 50, 70):
            print(f"   d = {dsub:2d}: lowest eigenvalue {wd[0]:.8f}")
    x = rng.normal(size=70); x /= np.linalg.norm(x)
    theta = x @ H @ x
    rho = np.linalg.norm(H @ x - theta * x)
    print(f"residual bound, Eq. (B.residualbound): random unit vector, Rayleigh quotient {theta:.4f}, residual {rho:.4f}, "
          f"distance to the nearest eigenvalue {np.abs(w0 - theta).min():.4f}")
    assert np.abs(w0 - theta).min() <= rho

    print("\n=== Table B.dense: cost of a dense diagonalization (numpy.linalg.eigh, random symmetric matrices)")
    rng = np.random.default_rng(1)
    print(f"{'n':>6} {'seconds':>9} {'ratio':>7} {'memory of the matrix':>22}")
    previous = None
    for n in (250, 500, 1000, 2000):
        M = rng.normal(size=(n, n)); M = M + M.T
        t0 = time.perf_counter(); np.linalg.eigh(M); dt = time.perf_counter() - t0
        ratio = "" if previous is None else f"{dt / previous:7.1f}"
        print(f"{n:6d} {dt:9.3f} {ratio:>7} {8 * n * n / 1e6:19.1f} MB")
        previous = dt
    print("memory of a dense real matrix and time extrapolated with n^3 from the last row:")
    for label, dim in (("pairing, 12 levels, 6 pairs (seniority zero)", comb(12, 6)),
                       ("Heisenberg ring, 16 sites, S^z = 0", comb(16, 8)),
                       ("Heisenberg ring, 24 sites, S^z = 0", comb(24, 12)),
                       ("Hubbard, 12 sites at half filling", comb(12, 6) ** 2)):
        seconds = previous * (dim / 2000) ** 3
        print(f"   {label:46s} dimension {dim:9d}: {8 * dim ** 2 / 1e9:10.3g} GB, {seconds:10.3g} s "
              f"= {seconds / 3.156e7:8.2g} years")
