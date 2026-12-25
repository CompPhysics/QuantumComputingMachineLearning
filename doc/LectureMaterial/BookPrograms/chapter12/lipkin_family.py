"""Chapter 12, Secs. 12.3 and 12.6: ground states of the Lipkin model as a data set.

The Hamiltonian is Eq. (3-lipkinquasispin) with eps = 1, W = 0 and
V = -chi/(N-1), so that chi is the coupling of the mean-field transition of
Sec. 3.6, Eq. (12-family).  In the block J = N/2 with an even number n of
promoted particles the ground state has N/2 + 1 real amplitudes.

    LipkinFamily(N=8, chi_max=2.4, points=81)
        .states, .energies      one ground state per coupling (rows, Dicke basis)
        .hamiltonian(chi)       the even-parity block H0 + chi H1
        .index(label)           "train", "validation", "interpolation", "gap", "extrapolation"
        .compact()              isometry onto ceil(log2(N/2+1)) qubits: |n/2> in binary
        .physical()             isometry onto N qubits: Dicke states, one qubit per doublet
    ensemble(states)            rho = sum_a p_a |psi_a><psi_a|, Eq. (12-rho), p_a = 1/M
    spectrum(rho)               eigenvalues in decreasing order and eigenvectors
    tail(eigenvalues, K)        discarded weight eps_K, Eq. (12-tail)
    entropy(eigenvalues)        von Neumann entropy in bits

Prints Tables 12-spectrum and 12-sizes and draws Fig. 12-spectrum.  3 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

from math import comb

import numpy as np


class LipkinFamily:
    def __init__(self, N=8, chi_max=2.4, points=81):
        self.N = N
        self.t = np.arange(points) / (points - 1)
        self.chi = chi_max * self.t
        self.n = np.arange(0, N + 1, 2)                  # particles in the upper level
        J, m = N / 2, self.n - N / 2
        self.H0 = np.diag(m)                             # eps J_z with eps = 1
        self.H1 = np.zeros((len(m), len(m)))
        for a, x in enumerate(m[:-1]):                   # <x+2| J_+^2 |x>, Eq. (3-ladder)
            jp2 = np.sqrt((J * (J + 1) - x * (x + 1)) * (J * (J + 1) - (x + 1) * (x + 2)))
            self.H1[a, a + 1] = self.H1[a + 1, a] = -jp2 / (2 * (N - 1))
        self.states, self.energies = [], []
        for chi in self.chi:
            E, C = np.linalg.eigh(self.hamiltonian(chi))
            self.states.append(C[:, 0] * np.sign(C[:, 0].sum()))
            self.energies.append(E[0])
        self.states, self.energies = np.array(self.states), np.array(self.energies)
        self.labels = self._split()

    def hamiltonian(self, chi):
        return self.H0 + chi * self.H1

    def _split(self):
        """Couplings below 0.75 chi_max outside a gap are split 2:1:1; the gap
        and everything above 0.75 chi_max are kept away from the training."""
        i = np.arange(len(self.t))
        labels = np.full(len(i), "train", dtype="<U16")
        labels[i % 4 == 2] = "validation"
        labels[i % 4 == 3] = "interpolation"
        labels[(self.t >= 0.40) & (self.t <= 0.50)] = "gap"
        labels[self.t > 0.75] = "extrapolation"
        return labels

    def index(self, label):
        return np.flatnonzero(self.labels == label)

    def compact(self):
        """Columns: the Dicke state with n promoted particles as the bit string of n/2."""
        d = len(self.n)
        return np.eye(2 ** int(np.ceil(np.log2(d))))[:, :d]

    def physical(self):
        """Columns: Dicke states, the normalized sum of all N-bit strings with n ones
        (n is the number m of particles in the upper level of the text)."""
        ones = np.array([bin(i).count("1") for i in range(2 ** self.N)])
        return np.stack([(ones == n) / np.sqrt(comb(self.N, int(n))) for n in self.n], axis=1)


def ensemble(states):
    return states.T @ states / len(states)


def spectrum(rho):
    w, v = np.linalg.eigh(rho)
    return np.clip(w[::-1], 0, None), v[:, ::-1]


def tail(eigenvalues, K):
    return float(np.sum(eigenvalues[K:]))


def entropy(eigenvalues):
    p = eigenvalues[eigenvalues > 1e-15]
    return float(-np.sum(p * np.log2(p)))


if __name__ == "__main__":
    from models import LipkinModel
    fam = LipkinFamily()

    # the even block agrees with the model class of chapter 3 and with the qubit Hamiltonian
    for chi in (0.7, 1.9):
        four = LipkinFamily(4)
        full = LipkinModel(4, eps=1.0, V=-chi / 3).quasispin_matrix()
        assert np.allclose(four.hamiltonian(chi), full[::2, ::2])
    assert abs(np.linalg.eigvalsh(LipkinFamily(4).hamiltonian(1.5))[0] + 2.645751) < 1e-6   # Table 3-lipkinhf
    D, C = fam.physical(), fam.compact()
    assert np.allclose(D.T @ D, np.eye(5)) and np.allclose(C.T @ C, np.eye(5))

    X = fam.states[fam.index("train")]
    lam, V = spectrum(ensemble(X))
    mu = X.mean(axis=0)
    lam_c, _ = spectrum(ensemble(X) - np.outer(mu, mu))
    gram = np.linalg.eigvalsh(X @ X.T / len(X))[::-1][:5]
    assert np.allclose(gram, lam, atol=1e-14)            # data matrix and Gram matrix
    print({l: len(fam.index(l)) for l in ("train", "validation", "interpolation", "gap", "extrapolation")})
    print("Table 12-spectrum: the ensemble of training ground states, N = 8")
    print(" K   lambda_K     eps_K        eps_K (centered)")
    for K in range(1, 5):
        assert tail(lam, K + 1) - 1e-15 <= tail(lam_c, K) <= tail(lam, K) + 1e-15   # interlacing
        print(f" {K}   {lam[K-1]:.3e}   {tail(lam, K):.3e}   {tail(lam_c, K):.3e}")
    print(f" 5   {lam[4]:.3e}")
    print(f"entropy {entropy(lam):.3f} bits; |mu|^2 = {mu @ mu:.4f}")

    # two particles: the arc on the Bloch sphere
    two = LipkinFamily(2)
    th = np.arctan(two.chi)
    assert np.allclose(two.states, np.c_[np.cos(th / 2), np.sin(th / 2)])
    r = np.hypot(np.sin(th).mean(), np.cos(th).mean())
    eps1 = tail(spectrum(ensemble(two.states))[0], 1)
    assert abs(eps1 - (1 - r) / 2) < 1e-12
    print(f"N = 2, all 81 couplings: |r| = {r:.4f}, eps_1 = {eps1:.4f}")

    print("Table 12-sizes: all 81 couplings, chi in [0, 2.4]")
    print("   N  dim  qubits  S (bits)   eps_2      eps_4      eps_8")
    for N in (8, 16, 32, 64, 128):
        f = LipkinFamily(N)
        w = np.linalg.svd(f.states, compute_uv=False) ** 2 / len(f.chi)   # accurate small values
        print(f"{N:4d} {len(f.n):4d} {int(np.ceil(np.log2(len(f.n)))):5d}   {entropy(w):7.2f}   "
              + "  ".join(f"{tail(w, K):.2e}" for K in (2, 4, 8)))

    import matplotlib.pyplot as plt
    import bookplot
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for k, n in enumerate(fam.n):
        ax[0].plot(fam.chi, fam.states[:, k], label=f"$m={n}$")
    tr = fam.index("train")
    ax[0].plot(fam.chi[tr], 0 * tr - 0.04, "k|", ms=6)
    ax[0].set_xlabel(r"coupling $\chi$"); ax[0].set_ylabel("amplitude $c_m$"); ax[0].legend(fontsize=8)
    K = np.arange(1, 5)
    ax[1].semilogy(np.arange(1, 6), lam, "o-", label=r"eigenvalue $\lambda_K$ of $\rho$")
    ax[1].semilogy(K, [tail(lam, k) for k in K], "s--", label=r"discarded weight $\varepsilon_K$")
    ax[1].semilogy(K, [tail(lam_c, k) for k in K], "^:", label=r"$\varepsilon_K$, centered")
    ax[1].set_xticks(range(1, 6)); ax[1].set_xlabel("$K$"); ax[1].legend(fontsize=8)
    fig.tight_layout(); bookplot.savefig(fig, 12, "spectrum")
