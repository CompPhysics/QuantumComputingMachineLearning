"""Appendix B, Sec. B.7.3: the generalized eigenvalue problem H c = E S c in a
non-orthogonal, nearly linearly dependent basis, and its cure by canonical
orthogonalization with a threshold, Eqs. (B.geneig)-(B.canonical).

The basis is the one of quantum subspace (Krylov) diagonalization: the states
|phi_k> = exp(-i H k dt)|phi_0>, k = 0..K-1, which a quantum computer prepares
by time evolution and whose overlaps S_kl = <phi_k|phi_l> and matrix elements
H_kl = <phi_k|H|phi_l> it measures with Hadamard tests (Sec. 4.7).  The model
is the pairing Hamiltonian with twelve levels and six pairs (dimension 924),
|phi_0> the uncorrelated reference state.  Measurement noise is imitated by
Gaussian noise on every matrix element.  Produces Table B.subspace.
NumPy only; three seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from models import PairingModel


class CanonicalOrthogonalization:
    """Reduce H c = E S c to an ordinary eigenvalue problem with X = V s^{-1/2},
    keeping only the eigenvalues s_i of S above threshold * s_max."""

    def __init__(self, S, threshold=1e-10):
        s, V = np.linalg.eigh(S)
        self.eigenvalues = s[::-1]
        keep = s > threshold * s[-1]
        self.kept = int(keep.sum())
        self.X = V[:, keep] / np.sqrt(s[keep])
        self.condition = s[keep].max() / s[keep].min()

    def solve(self, H):
        """Eigenvalues and coefficient vectors c of H c = E S c in the kept subspace."""
        E, C = np.linalg.eigh(self.X.conj().T @ H @ self.X)
        return E, self.X @ C


def krylov_matrices(energies, weights, K, dt):
    """S_kl and H_kl for |phi_k> = exp(-i H k dt)|phi_0>, from the spectral
    decomposition of |phi_0>: weights_j = |<j|phi_0>|^2."""
    k = np.arange(K)
    phases = np.exp(-1j * np.outer(energies, k[None, :] - k[:, None]).reshape(len(energies), K, K) * dt)
    S = np.tensordot(weights, phases, axes=1)
    H = np.tensordot(weights * energies, phases, axes=1)
    return S, H


def hermitian_noise(K, eta, rng):
    N = eta * (rng.normal(size=(K, K)) + 1j * rng.normal(size=(K, K))) / np.sqrt(2)
    return (N + N.conj().T) / np.sqrt(2)


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    model = PairingModel(12, g=1.0)
    configs, Hmat = model.seniority_zero_matrix(6)
    E, V = np.linalg.eigh(Hmat)
    ref = configs.index(tuple(range(6)))
    weights = V[ref] ** 2                                  # |<j|phi_0>|^2
    E0 = E[0]
    dt = np.pi / (E[-1] - E[0])                            # the spectrum covers half a period
    print(f"=== Pairing model, dimension {len(E)}: E_0 = {E0:.8f}, reference energy {weights @ E:.4f}, dt = {dt:.5f}")

    print("\n=== Exact matrix elements: energy error and conditioning against the number of basis states")
    print(f"{'K':>4} {'kappa(S)':>10} {'smallest s':>11} {'error, no threshold':>20} {'error, threshold 1e-10':>23} {'kept':>5}")
    for K in (2, 4, 6, 8, 10, 14, 20):
        S, H = krylov_matrices(E, weights, K, dt)
        s = np.linalg.eigvalsh(S)
        raw = CanonicalOrthogonalization(S, threshold=0.0) if s[0] > 0 else None
        e_raw = raw.solve(H)[0][0] - E0 if raw else float("nan")
        cut = CanonicalOrthogonalization(S, threshold=1e-10)
        print(f"{K:4d} {s[-1] / abs(s[0]):10.1e} {s[0]:11.1e} {e_raw:20.3e} {cut.solve(H)[0][0] - E0:23.3e} {cut.kept:5d}")

    print("\n=== Table B.subspace: K = 10 basis states, Gaussian noise of standard deviation eta on S_kl and")
    print("    eta |E_0| on H_kl; 200 noise samples: states kept (median), median |E - E_0|, fraction of runs with E < E_0")
    K = 10
    S, H = krylov_matrices(E, weights, K, dt)
    exact_error = CanonicalOrthogonalization(S, threshold=1e-12).solve(H)[0][0] - E0
    print(f"noise-free error with K = {K}: {exact_error:.3e}")
    print("eigenvalues of S:", " ".join(f"{x:.1e}" for x in np.linalg.eigvalsh(S)[::-1]))
    etas = (1e-6, 1e-4, 1e-2)
    rng = np.random.default_rng(2026)
    samples = {eta: [(hermitian_noise(K, eta, rng), abs(E0) * hermitian_noise(K, eta, rng)) for _ in range(200)]
               for eta in etas}
    indefinite = {eta: np.mean([np.linalg.eigvalsh(S + dS)[0] <= 0 for dS, _ in samples[eta]]) for eta in etas}
    print("fraction of samples with an indefinite S (no solution without a threshold):",
          ", ".join(f"eta = {eta:.0e}: {indefinite[eta]:.2f}" for eta in etas))
    print(f"{'threshold':>10} " + " ".join(f"{'eta = ' + format(eta, '.0e'):>26}" for eta in etas))
    for threshold in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
        cells = []
        for eta in etas:
            errors, kept = [], []
            for dS, dH in samples[eta]:
                solver = CanonicalOrthogonalization(S + dS, threshold=threshold)
                errors.append(solver.solve(H + dH)[0][0] - E0)
                kept.append(solver.kept)
            errors = np.array(errors)
            cells.append(f"{np.median(kept):3.0f} {np.median(np.abs(errors)):10.2e} {np.mean(errors < 0):6.2f}")
        print(f"{threshold:10.0e} " + " ".join(f"{c:>26}" for c in cells))
    print("noise-free energies of the truncated problem, for comparison:")
    for kept_target, threshold in ((7, 1e-7), (5, 1e-5), (4, 1e-4), (3, 1e-3), (2, 1e-2)):
        solver = CanonicalOrthogonalization(S, threshold=threshold)
        print(f"   threshold {threshold:.0e}: {solver.kept} states kept, error {solver.solve(H)[0][0] - E0:.3e}, "
              f"kappa of the kept block {solver.condition:.1e}")
