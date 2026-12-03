"""Appendix B, Sec. B.7: the singular value decomposition and what it is used for.

* A matrix that cannot be diagonalized has an SVD, Eq. (B.svd); the singular
  values are the square roots of the eigenvalues of X^dagger X, Eq. (B.svdeigen),
  but computing them that way squares the condition number.
* The pseudoinverse, Eq. (B.pseudoinverse): least-squares solutions and
  rank-deficient systems.
* The Eckart-Young theorem, Eq. (B.eckartyoung), for the ground state of the
  Heisenberg chain cut in the middle: the Schmidt decomposition of
  Eq. (2.schmidt) truncated to chi terms is the best approximation of that
  rank (Table B.schmidt).

NumPy only; two seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from models import HeisenbergModel


def pseudoinverse(X, cutoff=1e-12):
    """X^+ = V Sigma^+ U^dagger; singular values below cutoff * sigma_0 are treated as zero."""
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    keep = s > cutoff * s[0]
    return (Vh[keep].conj().T / s[keep]) @ U[:, keep].conj().T


def truncate(C, chi):
    """Best rank-chi approximation of C in the Frobenius and in the spectral norm."""
    U, s, Vh = np.linalg.svd(C, full_matrices=False)
    return (U[:, :chi] * s[:chi]) @ Vh[:chi]


def chain_ground_state(n_sites):
    """Ground state of the open antiferromagnetic Heisenberg chain as a vector
    of length 2^n (qubit 0 is the most significant bit), from the S^z = 0 block."""
    states, H = HeisenbergModel(n_sites, J=1.0, periodic=False).sector_matrix()
    w, V = np.linalg.eigh(H)
    psi = np.zeros(2 ** n_sites)
    psi[states] = V[:, 0]
    return w[0], psi


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    rng = np.random.default_rng(2026)

    print("=== A matrix that cannot be diagonalized")
    X = np.array([[1.0, -1.0], [1.0, -1.0]])
    U, s, Vh = np.linalg.svd(X)
    print("X = [[1, -1], [1, -1]]: eigenvalues", np.linalg.eigvals(X), " X^2 = 0:", np.allclose(X @ X, 0),
          " singular values", s)
    assert np.allclose((U * s) @ Vh, X) and np.allclose(s, [2, 0])

    print("\n=== Singular values and the eigenvalues of X^dagger X")
    A = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    s = np.linalg.svd(A, compute_uv=False)
    print("singular values           ", s)
    print("sqrt of eig(A^dagger A)   ", np.sqrt(np.linalg.eigvalsh(A.conj().T @ A))[::-1])
    Hm = rng.normal(size=(4, 4)); Hm = Hm + Hm.T
    assert np.allclose(np.sort(np.linalg.svd(Hm, compute_uv=False)), np.sort(np.abs(np.linalg.eigvalsh(Hm))))
    print("Hermitian matrix: singular values = |eigenvalues|: checked")
    # a 60 x 12 matrix with prescribed singular values between 1 and 1e-7
    exact = np.logspace(0, -7, 12)
    U, _ = np.linalg.qr(rng.normal(size=(60, 12)))
    V, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    X = (U * exact) @ V.T
    direct = np.linalg.svd(X, compute_uv=False)
    via_product = np.sqrt(np.abs(np.linalg.eigvalsh(X.T @ X)))[::-1]
    print(f"kappa(X) = 1e7, kappa(X^T X) = 1e14: relative error of the smallest singular value "
          f"{abs(direct[-1] - exact[-1]) / exact[-1]:.1e} (SVD), {abs(via_product[-1] - exact[-1]) / exact[-1]:.1e} (through X^T X)")

    print("\n=== The pseudoinverse")
    A = rng.normal(size=(8, 3)); b = rng.normal(size=8)
    x = pseudoinverse(A) @ b
    assert np.allclose(x, np.linalg.lstsq(A, b, rcond=None)[0]) and np.allclose(pseudoinverse(A), np.linalg.pinv(A))
    print(f"overdetermined 8 x 3 system: x = A^+ b is the least-squares solution, |A^T (A x - b)| = {np.linalg.norm(A.T @ (A @ x - b)):.1e}")
    S = np.array([[2.0, 1.0, 3.0], [1.0, 1.0, 2.0], [3.0, 2.0, 5.0]])          # third row/column = sum of the first two
    print("singular 3 x 3 matrix, singular values", np.linalg.svd(S, compute_uv=False))
    b = S @ np.array([1.0, 1.0, 1.0])
    xp = pseudoinverse(S) @ b
    print("solutions of S x = b form a line; the pseudoinverse returns the shortest one:", xp, " |S x - b| =",
          f"{np.linalg.norm(S @ xp - b):.1e}")
    assert np.linalg.norm(xp) < np.linalg.norm([1.0, 1.0, 1.0])

    print("\n=== Table B.schmidt: Heisenberg chain, 12 sites, ground state cut into 6 + 6 sites")
    E0, psi = chain_ground_state(12)
    C = psi.reshape(64, 64)                                  # c_ij of Eq. (2.cij)
    s = np.linalg.svd(C, compute_uv=False)
    p = s ** 2
    entropy = -np.sum(p[p > 1e-30] * np.log2(p[p > 1e-30]))
    rank = int(np.sum(s > 1e-12))
    print(f"E_0 = {E0:.8f}; Schmidt rank {rank} of 64; entanglement entropy {entropy:.4f} bits")
    print("largest Schmidt coefficients", s[:8])
    print(f"{'chi':>4} {'discarded weight':>17} {'||C - C_chi||_F':>16} {'||C - C_chi||_2':>16} {'sigma_chi':>10} {'overlap^2':>10}")
    for chi in (1, 2, 4, 8, 16, 32):
        Cc = truncate(C, chi)
        eps = np.sum(p[chi:])
        fro, spec = np.linalg.norm(C - Cc), np.linalg.svd(C - Cc, compute_uv=False)[0]
        overlap2 = np.sum(C * Cc) ** 2 / np.sum(Cc ** 2)     # normalized truncated state
        print(f"{chi:4d} {eps:17.3e} {fro:16.3e} {spec:16.3e} {s[chi]:10.3e} {overlap2:10.6f}")
        assert np.isclose(fro ** 2, eps) and np.isclose(spec, s[chi]) and np.isclose(overlap2, 1 - eps)
    # no other matrix of the same rank does better: random rank-4 competitors
    best = np.linalg.norm(C - truncate(C, 4))
    worse = min(np.linalg.norm(C - (lambda Q: Q @ (Q.T @ C))(np.linalg.qr(rng.normal(size=(64, 4)))[0])) for _ in range(200))
    print(f"rank 4: truncated SVD error {best:.4f}; best of 200 random rank-4 projections {worse:.4f}")
    assert best < worse
    print("\nSchmidt rank and entropy for every cut of the chain:")
    for cut in range(1, 12):
        sv = np.linalg.svd(psi.reshape(2 ** cut, 2 ** (12 - cut)), compute_uv=False)
        pc = sv ** 2; pc = pc[pc > 1e-30]
        print(f"  {cut:2d} | {12 - cut:2d}: rank {int(np.sum(sv > 1e-12)):3d} of {min(2 ** cut, 2 ** (12 - cut)):3d}, "
              f"S = {-np.sum(pc * np.log2(pc)):.4f}, terms for weight 1 - 1e-6: {int(np.argmax(np.cumsum(sv ** 2) > 1 - 1e-6)) + 1}")
