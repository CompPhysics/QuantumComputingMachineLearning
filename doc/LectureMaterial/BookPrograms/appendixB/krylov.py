"""Appendix B, Sec. B.6: the power method and the Lanczos algorithm, the
classical relatives of imaginary-time evolution (Sec. 4.10), phase estimation
(chapter 5) and the filters of chapter 7.

    power_method(matvec, v0, m, shift)   Rayleigh quotients of (shift - H)^k v0
    Lanczos(matvec, n, reorthogonalize)  three-term recurrence, Eq. (B.lanczosrec)
        .run(v0, m)                      alpha, beta and the Lanczos vectors
        .ritz(k)                         Ritz values and residuals |beta y|, Eq. (B.ritzresidual)

Test matrix: the pairing model of Eq. (3.pairingH) with twelve levels and six
pairs, xi = 1, g = 1, in the seniority-zero space of dimension 924, starting
from the uncorrelated reference state.  Produces Table B.krylov and
Fig. B.krylov.  NumPy and matplotlib; three seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from models import PairingModel
from matrixfunctions import expm_hermitian


def power_method(matvec, v0, m, shift):
    """Apply (shift - H) m times; return the Rayleigh quotients <v|H|v> after
    every step.  With shift above the spectrum the lowest state dominates."""
    v = v0 / np.linalg.norm(v0)
    energies = []
    for _ in range(m):
        w = matvec(v)
        energies.append(np.vdot(v, w).real)          # Rayleigh quotient of the current vector
        v = shift * v - w
        v /= np.linalg.norm(v)
    return np.array(energies)


class Lanczos:
    """Lanczos tridiagonalization of a Hermitian matrix given by its action."""

    def __init__(self, matvec, n, reorthogonalize=True):
        self.matvec, self.n, self.reorthogonalize = matvec, n, reorthogonalize

    def run(self, v0, m, tol=1e-12):
        q = v0 / np.linalg.norm(v0)
        Q = np.zeros((self.n, m), dtype=q.dtype)
        alpha, beta = np.zeros(m), np.zeros(m)
        q_prev, b_prev = np.zeros_like(q), 0.0
        for k in range(m):
            Q[:, k] = q
            w = self.matvec(q)                            # the only use made of the matrix
            alpha[k] = np.vdot(q, w).real                 # alpha_k = <q_k|H|q_k>
            w = w - alpha[k] * q - b_prev * q_prev        # the remainder r_k
            if self.reorthogonalize:
                for _ in range(2):                        # Gram-Schmidt against all earlier vectors
                    w = w - Q[:, :k + 1] @ (Q[:, :k + 1].conj().T @ w)
            beta[k] = np.linalg.norm(w)
            if beta[k] < tol:                             # invariant subspace: the Ritz values are exact
                m = k + 1
                break
            q_prev, b_prev = q, beta[k]
            q = w / beta[k]
        self.alpha, self.beta, self.Q = alpha[:m], beta[:m], Q[:, :m]
        return self

    def tridiagonal(self, k=None):
        k = len(self.alpha) if k is None else k
        return np.diag(self.alpha[:k]) + np.diag(self.beta[:k - 1], 1) + np.diag(self.beta[:k - 1], -1)

    def ritz(self, k=None):
        """Ritz values theta_i of the first k steps and the residual norms
        ||H x_i - theta_i x_i|| = beta_{k-1} |y_{k-1,i}| of the Ritz vectors."""
        k = len(self.alpha) if k is None else k
        theta, Y = np.linalg.eigh(self.tridiagonal(k))
        return theta, self.beta[k - 1] * np.abs(Y[-1]), Y


if __name__ == "__main__":
    from bookplot import savefig, plt
    np.set_printoptions(precision=8, suppress=True)

    model = PairingModel(12, g=1.0)
    configs, H = model.seniority_zero_matrix(6)
    n = len(configs)
    E = np.linalg.eigvalsh(H)
    E0, E1, Emax = E[0], E[1], E[-1]
    ref = np.zeros(n); ref[configs.index(tuple(range(6)))] = 1.0       # six pairs in the six lowest levels
    matvec = lambda v: H @ v
    print(f"=== Pairing model, 12 levels, 6 pairs, g = 1: dimension {n}")
    print(f"E_0 = {E0:.10f}, E_1 = {E1:.10f}, E_max = {Emax:.10f}; reference energy {H[0, 0] if configs[0] == tuple(range(6)) else ref @ H @ ref:.4f}")
    gs = np.linalg.eigh(H)[1][:, 0]
    print(f"overlap of the reference state with the ground state: |<ref|0>|^2 = {(ref @ gs) ** 2:.4f}")

    shift = np.abs(H).sum(axis=1).max()                   # Gershgorin: no eigenvalue lies above this
    rho = (shift - E1) / (shift - E0)
    gamma = (E1 - E0) / (Emax - E1)
    print(f"Gershgorin bound on the spectrum: {shift:.4f}; power-method ratio rho = {rho:.5f}, "
          f"energy error per step rho^2 = {rho ** 2:.5f}")
    cheb = (1 + 2 * gamma + 2 * np.sqrt(gamma * (1 + gamma))) ** -2       # asymptotic rate of 1/T_m(1 + 2 gamma)^2
    print(f"relative gap gamma = (E_1 - E_0)/(E_max - E_1) = {gamma:.5f}; "
          f"Kaniel-Paige bound on the Lanczos error per step: {cheb:.4f}  (exp(-4 sqrt(gamma)) = {np.exp(-4 * np.sqrt(gamma)):.4f})")

    m_max = 60
    e_power = power_method(matvec, ref, 2000, shift) - E0
    lan = Lanczos(matvec, n).run(ref, m_max)
    e_lanczos = np.array([lan.ritz(k)[0][0] - E0 for k in range(1, m_max + 1)])
    print("\n=== Table B.krylov: error of the ground-state energy after m applications of H")
    print(f"{'m':>5} {'power method':>14} {'Lanczos':>12} {'Ritz residual':>14} {'residual^2/gap':>15}")
    for m in (1, 5, 10, 20, 30, 40):
        theta, res, _ = lan.ritz(m)
        print(f"{m:5d} {e_power[m - 1]:14.3e} {e_lanczos[m - 1]:12.3e} {res[0]:14.3e} {res[0] ** 2 / (E1 - E0):15.3e}")
    for target in (1e-3, 1e-6, 1e-10):
        mp = int(np.argmax(e_power < target)) + 1 if (e_power < target).any() else None
        ml = int(np.argmax(e_lanczos < target)) + 1
        print(f"error below {target:.0e}: Lanczos after {ml} applications, power method after {mp}")
    fit = np.polyfit(np.arange(10, 30), np.log(e_lanczos[9:29]), 1)[0]
    fitp = np.polyfit(np.arange(100, 300), np.log(e_power[99:299]), 1)[0]
    print(f"observed decay per step: Lanczos {np.exp(fit):.4f}, power method {np.exp(fitp):.5f} (rho^2 = {rho ** 2:.5f})")
    assert (np.diff(e_lanczos[:35]) <= 1e-12).all() and e_lanczos[:35].min() > -1e-10      # variational, monotone

    # the Ritz residual from the last component of the eigenvector of T is the true residual
    theta, res, Y = lan.ritz(20)
    x = lan.Q[:, :20] @ Y[:, 0]
    true_res = np.linalg.norm(H @ x - theta[0] * x)
    print(f"m = 20: |beta y| = {res[0]:.6e}, ||H x - theta x|| = {true_res:.6e}, error {theta[0] - E0:.3e}")
    assert np.isclose(res[0], true_res, rtol=1e-6) and theta[0] - E0 <= res[0]

    print("\n=== Imaginary time as a power method: exp(-tau H) on the same start vector")
    for tau in (1.0, 2.0, 4.0, 8.0):
        psi = expm_hermitian(H, -tau) @ ref
        e_tau = psi @ H @ psi / (psi @ psi) - E0
        print(f"tau = {tau:4.1f}: energy error {e_tau:.3e}   (decay factor exp(-2 (E_1 - E_0)) = {np.exp(-2 * (E1 - E0)):.4f} per unit of tau)")

    print("\n=== Loss of orthogonality without reorthogonalization")
    plain = Lanczos(matvec, n, reorthogonalize=False).run(ref, 200)
    full = Lanczos(matvec, n, reorthogonalize=True).run(ref, 200)
    ortho_plain, ortho_full, ghosts = [], [], []
    steps = np.arange(5, 201, 5)
    for k in steps:
        Qp, Qf = plain.Q[:, :k], full.Q[:, :k]
        ortho_plain.append(np.abs(Qp.T @ Qp - np.eye(k)).max())
        ortho_full.append(np.abs(Qf.T @ Qf - np.eye(k)).max())
        ghosts.append(int(np.sum(np.abs(plain.ritz(k)[0] - E0) < 1e-8)))
    for k in (20, 40, 60, 100, 200):
        i = list(steps).index(k)
        print(f"m = {k:3d}: max |Q^T Q - I| = {ortho_plain[i]:.1e} (plain), {ortho_full[i]:.1e} (reorthogonalized); "
              f"Ritz values within 1e-8 of E_0: {ghosts[i]} (plain), {int(np.sum(np.abs(full.ritz(k)[0] - E0) < 1e-8))}")
    print(f"plain Lanczos, 200 steps: lowest Ritz value still correct to {abs(plain.ritz(200)[0][0] - E0):.1e}")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ms = np.arange(1, m_max + 1)
    axes[0].semilogy(ms, np.maximum(e_power[:m_max], 1e-16), "s-", ms=3, label="power method, $(c-H)^m$")
    axes[0].semilogy(ms, np.maximum(e_lanczos, 1e-16), "o-", ms=3, label="Lanczos, lowest Ritz value")
    axes[0].semilogy(ms, e_lanczos[9] * cheb ** (ms - 10.0), "k:", lw=1, label="slope of the Kaniel-Paige bound")
    axes[0].set_xlabel("applications of $H$, $m$"); axes[0].set_ylabel("error of the ground-state energy")
    axes[0].set_ylim(1e-15, 30); axes[0].legend(fontsize=8)
    axes[1].semilogy(steps, ortho_plain, "o-", ms=3, label=r"$\max|Q^TQ-I|$, plain")
    axes[1].semilogy(steps, np.maximum(ortho_full, 1e-17), "s-", ms=3, label="reorthogonalized")
    axes[1].set_xlabel("Lanczos steps $m$"); axes[1].set_ylabel("loss of orthogonality"); axes[1].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.04))
    ax2 = axes[1].twinx()
    ax2.step(steps, ghosts, where="post", color="tab:red", lw=1)
    ax2.set_ylabel("copies of $E_0$ among the Ritz values", color="tab:red")
    ax2.set_yticks(range(0, max(ghosts) + 2))
    fig.tight_layout()
    path = savefig(fig, "appendixB", "krylov")
    print("\nfigure written to", path.relative_to(path.parents[2]))
