"""Appendix B, Sec. B.2: norms of vectors and matrices, and the condition number.

* The three matrix norms used in the notes -- spectral (operator) norm,
  Frobenius norm and trace norm -- as functions of the singular values,
  Eq. (B.schatten), and the Frobenius norm as a trace, Eq. (B.frobtrace).
* Pauli strings are orthogonal in the Hilbert-Schmidt inner product, so a
  Pauli sum H = sum_k c_k P_k satisfies ||H||_F^2 = 2^n sum_k |c_k|^2 and
  ||H||_2 <= sum_k |c_k|, Eq. (B.paulinorms); the three numbers for the four
  model Hamiltonians of Table 5.models (the lower bound is the new one).
* Distances between unitaries: ||exp(-iAt) - exp(-iBt)|| <= t ||A - B||,
  Eq. (B.expbound), with ||U^r - V^r|| <= r ||U - V|| and the error of an
  expectation value, Eqs. (4.telescope) and (4.observable).
* The condition number: the error amplification of a linear system,
  Eq. (B.condition), for the Poisson matrix of Eq. (5.poissonmatrix).

NumPy only; two seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from pauli import PauliSum, string_matrix
from models import HeisenbergModel
from qpe_models import book_models
from matrixfunctions import expm_hermitian


def spectral_norm(A):
    """||A||_2 = largest singular value."""
    return np.linalg.svd(A, compute_uv=False)[0]


def frobenius_norm(A):
    """||A||_F = sqrt(Tr A^dagger A) = sqrt(sum of squared singular values)."""
    return np.sqrt(np.real(np.trace(A.conj().T @ A)))


def trace_norm(A):
    """||A||_1 = sum of the singular values."""
    return np.linalg.svd(A, compute_uv=False).sum()


def hs_inner(A, B):
    """Hilbert-Schmidt (Frobenius) inner product <A, B> = Tr(A^dagger B)."""
    return np.trace(A.conj().T @ B)


def pauli_norms(H):
    """For the traceless part of a PauliSum: (sqrt(sum c^2), ||H||_2, sum |c|)."""
    coeffs = np.array([c for label, c in H.terms.items() if set(label) != {"I"}])
    traceless = H.matrix() - H.terms.get("I" * H.n, 0.0) * np.eye(2 ** H.n)
    return np.sqrt(np.sum(np.abs(coeffs) ** 2)), spectral_norm(traceless), np.sum(np.abs(coeffs))


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    rng = np.random.default_rng(2026)

    print("=== Three norms from the singular values, Eq. (B.schatten)")
    A = rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))
    s = np.linalg.svd(A, compute_uv=False)
    print("singular values", s)
    print(f"spectral {spectral_norm(A):.6f} = sigma_0;  Frobenius {frobenius_norm(A):.6f} = sqrt(sum sigma^2) "
          f"{np.sqrt(np.sum(s ** 2)):.6f};  trace {trace_norm(A):.6f} = sum sigma")
    assert np.isclose(frobenius_norm(A) ** 2, np.sum(np.abs(A) ** 2)) and np.isclose(frobenius_norm(A), np.linalg.norm(A))
    assert s[0] <= frobenius_norm(A) <= np.sqrt(len(s)) * s[0] and frobenius_norm(A) <= s.sum()
    U, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    V, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    B = U @ A @ V.conj().T
    assert np.allclose([spectral_norm(B), frobenius_norm(B), trace_norm(B)],
                       [spectral_norm(A), frobenius_norm(A), trace_norm(A)])
    print("all three are unchanged by A -> U A V^dagger with unitary U, V: checked")
    x = rng.normal(size=3) + 1j * rng.normal(size=3)
    y = rng.normal(size=3) + 1j * rng.normal(size=3)
    assert abs(np.vdot(x, y)) <= np.linalg.norm(x) * np.linalg.norm(y)
    assert np.linalg.norm(A @ x) <= spectral_norm(A) * np.linalg.norm(x) + 1e-12

    print("\n=== Pauli strings are orthogonal in the Hilbert-Schmidt inner product")
    labels = [a + b for a in "IXYZ" for b in "IXYZ"]
    gram = np.array([[hs_inner(string_matrix(p), string_matrix(q)) for q in labels] for p in labels]) / 4
    assert np.allclose(gram, np.eye(16))
    print("two qubits: Tr(P_a P_b)/4 = delta_ab for all 16 strings")
    M = rng.normal(size=(4, 4)); M = M + M.T
    Hm = PauliSum.from_matrix(M)
    c = np.array(list(Hm.terms.values()))
    print(f"random real symmetric 4x4 matrix: ||M||_F^2 = {frobenius_norm(M) ** 2:.6f}, "
          f"4 sum c^2 = {4 * np.sum(np.abs(c) ** 2):.6f}")
    assert np.isclose(frobenius_norm(M) ** 2, 4 * np.sum(np.abs(c) ** 2))

    print("\n=== Eq. (B.paulinorms) for the models of Table 5.models: traceless part H' = sum_k c_k P_k")
    print(f"{'model':18s} {'qubits':>6} {'strings':>8} {'sqrt(sum c^2)':>14} {'||H_prime||_2':>14} {'sum |c|':>10} {'ratio':>7}")
    for name, H, *_ in book_models():
        l2, spec, l1 = pauli_norms(H)
        n_strings = sum(1 for label in H.terms if set(label) != {"I"})
        print(f"{name:18s} {H.n:6d} {n_strings:8d} {l2:14.4f} {spec:14.4f} {l1:10.4f} {l1 / spec:7.3f}")
        assert l2 <= spec + 1e-10 <= l1 + 1e-10
        Hp = H.matrix() - H.terms.get("I" * H.n, 0.0) * np.eye(2 ** H.n)
        assert np.isclose(frobenius_norm(Hp), np.sqrt(2 ** H.n) * l2)

    print("\n=== Distances between unitaries, Eqs. (B.expbound), (4.telescope) and (4.observable)")
    heis = HeisenbergModel(6, J=1.0)
    Hh = heis.full_matrix()
    Vp = PauliSum({"ZIIIII": 1.0, "IIXXII": 0.5}).matrix()
    print(f"{'delta':>8} {'t':>5} {'||exp(-iAt) - exp(-iBt)||':>26} {'t ||A - B||':>12}")
    for delta, t in ((0.01, 1.0), (0.01, 5.0), (0.1, 1.0), (0.1, 5.0)):
        Ua, Ub = expm_hermitian(Hh, -1j * t), expm_hermitian(Hh + delta * Vp, -1j * t)
        lhs, rhs = spectral_norm(Ua - Ub), t * delta * spectral_norm(Vp)
        print(f"{delta:8.2f} {t:5.1f} {lhs:26.6f} {rhs:12.6f}")
        assert lhs <= rhs + 1e-12
    U1, V1 = expm_hermitian(Hh, -0.1j), expm_hermitian(Hh + 0.1 * Vp, -0.1j)
    eps = spectral_norm(U1 - V1)
    for r in (1, 10, 50):
        d = spectral_norm(np.linalg.matrix_power(U1, r) - np.linalg.matrix_power(V1, r))
        print(f"r = {r:3d}: ||U^r - V^r|| = {d:.6f} <= r ||U - V|| = {r * eps:.6f}")
        assert d <= r * eps + 1e-12
    psi = np.zeros(64, complex); psi[int("010101", 2)] = 1.0
    O = PauliSum({"ZIIIII": 1.0}).matrix()
    Ur, Vr = np.linalg.matrix_power(U1, 10), np.linalg.matrix_power(V1, 10)
    dO = abs(np.vdot(Ur @ psi, O @ Ur @ psi) - np.vdot(Vr @ psi, O @ Vr @ psi))
    print(f"<Z_0> after ten steps differs by {dO:.6f} <= 2 ||O|| ||U^10 - V^10|| = {2 * spectral_norm(Ur - Vr):.6f}")
    assert dO <= 2 * spectral_norm(Ur - Vr)

    print("\n=== The condition number, Eq. (B.condition): the Poisson matrix of Eq. (5.poissonmatrix)")
    for N in (4, 16, 64):
        h = 1.0 / (N + 1)
        P = (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)) / h ** 2
        w, V = np.linalg.eigh(P)
        kappa = w[-1] / w[0]
        b = V[:, -1]                                  # right-hand side along the largest eigenvalue
        db = 1e-6 * V[:, 0]                           # perturbation along the smallest
        x, dx = np.linalg.solve(P, b), np.linalg.solve(P, db)
        amplification = (np.linalg.norm(dx) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b))
        rand = []
        for _ in range(200):
            b2, d2 = rng.normal(size=N), 1e-6 * rng.normal(size=N)
            x2, dx2 = np.linalg.solve(P, b2), np.linalg.solve(P, d2)
            rand.append((np.linalg.norm(dx2) / np.linalg.norm(x2)) / (np.linalg.norm(d2) / np.linalg.norm(b2)))
        print(f"N = {N:3d}: kappa = {kappa:9.2f} (4(N+1)^2/pi^2 = {4 * (N + 1) ** 2 / np.pi ** 2:9.2f}); "
              f"worst-case amplification {amplification:9.2f}, median for random b and db {np.median(rand):6.2f}")
        assert np.isclose(amplification, kappa)
