"""Appendix B, Sec. B.3: classical solvers for A x = b, the problem of the
HHL algorithm of Sec. 5.7.

    LUSolver(A)                   Gaussian elimination with partial pivoting,
        .solve(b), .determinant()   P A = L U, Eq. (B.lu); 2 n^3 / 3 operations
    thomas(lower, diag, upper, b) the O(n) elimination for a tridiagonal matrix
    conjugate_gradient(matvec, b) Eqs. (B.cgstep)-(B.cgbeta); needs only A p

The test matrix is the discretized second derivative of Eq. (5.poissonmatrix),
symmetric, positive definite and tridiagonal, with condition number
kappa ~ 4 (N+1)^2 / pi^2.  Table B.cg: iterations of the conjugate gradient
method against sqrt(kappa), Eq. (B.cgbound).  NumPy only; three seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np


class LUSolver:
    """P A = L U with partial pivoting; L (unit diagonal) and U share one array."""

    def __init__(self, A):
        self.lu = np.array(A, dtype=np.result_type(A, float))
        n = self.n = self.lu.shape[0]
        self.perm = np.arange(n)
        self.sign = 1.0
        for k in range(n - 1):
            pivot = k + np.argmax(np.abs(self.lu[k:, k]))        # largest element of the column
            if abs(self.lu[pivot, k]) == 0.0:
                raise np.linalg.LinAlgError("singular matrix")
            if pivot != k:
                self.lu[[k, pivot]] = self.lu[[pivot, k]]
                self.perm[[k, pivot]] = self.perm[[pivot, k]]
                self.sign = -self.sign
            self.lu[k + 1:, k] /= self.lu[k, k]                  # multipliers = column k of L
            self.lu[k + 1:, k + 1:] -= np.outer(self.lu[k + 1:, k], self.lu[k, k + 1:])

    def solve(self, b):
        y = np.array(b, dtype=self.lu.dtype)[self.perm]
        for i in range(1, self.n):                               # L y = P b
            y[i] -= self.lu[i, :i] @ y[:i]
        for i in range(self.n - 1, -1, -1):                      # U x = y
            y[i] = (y[i] - self.lu[i, i + 1:] @ y[i + 1:]) / self.lu[i, i]
        return y

    def determinant(self):
        return self.sign * np.prod(np.diag(self.lu))


def thomas(lower, diag, upper, b):
    """Solve a tridiagonal system in O(n): forward elimination, back substitution."""
    n = len(diag)
    d, x = np.array(diag, dtype=float), np.array(b, dtype=float)
    for i in range(1, n):
        w = lower[i - 1] / d[i - 1]
        d[i] -= w * upper[i - 1]
        x[i] -= w * x[i - 1]
    x[-1] /= d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (x[i] - upper[i] * x[i + 1]) / d[i]
    return x


def conjugate_gradient(matvec, b, tol=1e-10, max_iter=None):
    """Conjugate gradient for a Hermitian positive-definite matrix given by its
    action; stops when ||r|| <= tol ||b||.  Returns x and the residual norms."""
    b = np.asarray(b)
    x = np.zeros_like(b)
    r = b.copy()                                  # r_0 = b - A x_0 with x_0 = 0
    p = r.copy()
    rs = np.vdot(r, r).real
    history = [np.sqrt(rs)]
    for _ in range(max_iter or 10 * len(b)):
        if history[-1] <= tol * history[0]:
            break
        Ap = matvec(p)
        alpha = rs / np.vdot(p, Ap).real
        x = x + alpha * p                         # x_{k+1} = x_k + alpha_k p_k
        r = r - alpha * Ap                        # r_{k+1} = r_k - alpha_k A p_k
        rs_new = np.vdot(r, r).real
        p = r + (rs_new / rs) * p                 # beta_k = |r_{k+1}|^2 / |r_k|^2
        rs = rs_new
        history.append(np.sqrt(rs))
    return x, np.array(history)


def poisson_matrix(N):
    """(1/h^2) tridiag(-1, 2, -1), h = 1/(N+1): Eq. (5.poissonmatrix)."""
    h = 1.0 / (N + 1)
    return (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h ** 2


def poisson_matvec(N):
    h2 = (N + 1) ** 2
    def matvec(v):
        w = 2 * v
        w[1:] -= v[:-1]
        w[:-1] -= v[1:]
        return w * h2
    return matvec


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    rng = np.random.default_rng(2026)

    print("=== LU decomposition with partial pivoting")
    A = np.array([[1e-20, 1.0], [1.0, 1.0]])
    print("pivoting: A = [[1e-20, 1], [1, 1]], b = (1, 2); solution", LUSolver(A).solve([1.0, 2.0]),
          " (without the row exchange: x_0 = 0)")
    M = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    lu = LUSolver(M)
    b = rng.normal(size=6)
    assert np.allclose(M @ lu.solve(b), b) and np.isclose(lu.determinant(), np.linalg.det(M))
    print(f"random complex 6 x 6 matrix: residual {np.linalg.norm(M @ lu.solve(b) - b):.1e}, "
          f"determinant from the diagonal of U agrees with numpy")

    print("\n=== The Poisson system of Sec. 5.7.4, -u'' = sin(pi x), N = 4")
    N = 4
    xg = np.arange(1, N + 1) / (N + 1)
    P, rhs = poisson_matrix(N), np.sin(np.pi * xg)
    h2 = (N + 1) ** 2
    u_lu = LUSolver(P).solve(rhs)
    u_th = thomas(-h2 * np.ones(N - 1), 2 * h2 * np.ones(N), -h2 * np.ones(N - 1), rhs)
    u_cg, hist = conjugate_gradient(poisson_matvec(N), rhs)
    print("eigenvalues", np.linalg.eigvalsh(P), " kappa =", round(np.linalg.cond(P), 2))
    print("LU    ", u_lu, "\nThomas", u_th, "\nCG    ", u_cg, f"({len(hist) - 1} iteration)")
    print(f"max |u - sin(pi x)/pi^2| = {np.abs(u_lu - np.sin(np.pi * xg) / np.pi ** 2).max():.1e}")
    assert np.allclose(u_lu, u_th) and np.allclose(u_lu, u_cg) and len(hist) == 2
    print("this right-hand side is an eigenvector of the matrix: one conjugate-gradient step is exact")

    print("\n=== Table B.cg: conjugate gradient on the Poisson matrix, random right-hand side, tolerance 1e-10")
    print(f"{'N':>6} {'kappa':>12} {'sqrt(kappa)':>12} {'iterations':>11} {'bound':>8} {'iter/sqrt(kappa)':>17} {'error':>9}")
    for N in (16, 64, 256, 1024, 4096):
        kappa = 1.0 / np.tan(np.pi / (2 * (N + 1))) ** 2          # lambda_max / lambda_min exactly
        b = rng.normal(size=N)
        x, hist = conjugate_gradient(poisson_matvec(N), b, tol=1e-10)
        h2 = (N + 1) ** 2
        exact = thomas(-h2 * np.ones(N - 1), 2 * h2 * np.ones(N), -h2 * np.ones(N - 1), b)
        err = np.linalg.norm(x - exact) / np.linalg.norm(exact)
        bound = int(np.ceil(0.5 * np.sqrt(kappa) * np.log(2e10)))
        print(f"{N:6d} {kappa:12.1f} {np.sqrt(kappa):12.1f} {len(hist) - 1:11d} {bound:8d} "
              f"{(len(hist) - 1) / np.sqrt(kappa):17.2f} {err:9.1e}")
        assert len(hist) - 1 <= N + 5

    print("\n=== A matrix with a clustered spectrum: iterations follow sqrt(kappa), not n")
    n = 2000
    print(f"{'kappa':>8} {'iterations':>11} {'sqrt(kappa) ln(2/eps)/2':>24}")
    for kappa in (10, 100, 1000, 10000):
        eig = np.linspace(1.0, kappa, n)                           # diagonal matrix, eigenvalues in [1, kappa]
        x, hist = conjugate_gradient(lambda v: eig * v, rng.normal(size=n), tol=1e-10)
        print(f"{kappa:8d} {len(hist) - 1:11d} {0.5 * np.sqrt(kappa) * np.log(2e10):24.0f}")
