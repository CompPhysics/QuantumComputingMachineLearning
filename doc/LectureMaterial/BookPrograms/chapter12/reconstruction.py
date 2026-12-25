"""Chapter 12, Secs. 12.6 and 12.8: what the trained encoders do at couplings they have not seen.

    encoders(fam)                 the trained three-qubit encoders with one and two latent qubits
    latent_hamiltonian(W, H)      W^T H W, Eq. (12-heff)
    continuation_basis(states)    orthonormal basis of a few ground states (eigenvector continuation)

Prints Tables 12-reconstruction and 12-energies and draws Fig. 12-reconstruction.  10 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from classical_autoencoder import best_nonlinear
from lipkin_family import LipkinFamily, ensemble, spectrum
from quantum_autoencoder import best_encoder, factors

REGIONS = ("interpolation", "gap", "extrapolation")


def encoders(fam):
    A = fam.compact() @ factors(fam.states[fam.index("train")])
    return {1: best_encoder(A, 1, 4)[:2], 2: best_encoder(A, 2, 6)[:2]}


def latent_hamiltonian(W, H):
    return W.T @ H @ W


def continuation_basis(states):
    return np.linalg.qr(states.T)[0]


if __name__ == "__main__":
    fam = LipkinFamily()
    X, B = fam.states, fam.compact()
    lam, V = spectrum(ensemble(X[fam.index("train")]))
    enc = encoders(fam)

    curves = {}
    for n_A, (qae, theta) in enc.items():
        q, F = qae.fidelities(theta, X @ B.T)
        assert np.all(q ** 2 <= F + 1e-12) and np.all(F <= q + 1e-12)
        curves[f"QAE, {n_A} qubit{'s' * (n_A > 1)}, all runs"] = 1 - F
        curves[f"QAE, {n_A} qubit{'s' * (n_A > 1)}, trash 0"] = 1 - q
        P = V[:, :qae.K]
        curves[f"PCA, K = {qae.K}"] = np.sum((X - X @ P @ P.T) ** 2, axis=1)
    ae = best_nonlinear(fam)
    curves["nonlinear, k = 1"] = np.sum((X - np.sum(X * ae.reconstruct(X), axis=1)[:, None] * ae.reconstruct(X)) ** 2, axis=1)
    print("Table 12-reconstruction: mean infidelity")
    print(f"{'':26s}" + "".join(f"{r:>15s}" for r in REGIONS))
    for name, c in curves.items():
        print(f"{name:26s}" + "".join(f"{c[fam.index(r)].mean():15.2e}" for r in REGIONS))

    print("\nTable 12-energies: mean of E_eff - E_0 per particle, from the coupling alone")
    print(f"{'':26s}" + "".join(f"{r:>15s}" for r in REGIONS))
    bases = {f"encoder, {n_A} qubit{'s' * (n_A > 1)}": B.T @ qae.isometry(theta) for n_A, (qae, theta) in enc.items()}
    leak = max(np.linalg.norm(B @ (B.T @ q.isometry(t)) - q.isometry(t)) for q, t in enc.values())
    tr = fam.index("train")
    for K in (2, 4):
        pick = tr[np.round(np.linspace(0, len(tr) - 1, K)).astype(int)]
        bases[f"{K} ground states"] = continuation_basis(X[pick])
        print(f"  ({K} ground states at chi = {', '.join(f'{c:.2f}' for c in fam.chi[pick])})")
    energy = {}
    for name, W in bases.items():
        # the three unused levels of the register are not physical: orthonormalize inside the sector
        W = np.linalg.qr(W)[0]
        E = np.array([np.linalg.eigvalsh(latent_hamiltonian(W, fam.hamiltonian(c)))[0] for c in fam.chi])
        assert np.all(E >= fam.energies - 1e-12)
        energy[name] = (E - fam.energies) / fam.N
        print(f"{name:26s}" + "".join(f"{energy[name][fam.index(r)].mean():15.2e}" for r in REGIONS))
    print(f"norm of the encoder columns outside the physical sector: {leak:.1e}")

    import matplotlib.pyplot as plt
    import bookplot
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    style = {"QAE, 1 qubit, all runs": "C0-", "QAE, 1 qubit, trash 0": "C0:", "QAE, 2 qubits, all runs": "C1-", "nonlinear, k = 1": "k--"}
    for name, s in style.items():
        ax[0].semilogy(fam.chi, np.maximum(curves[name], 1e-12), s, label=name.replace("k = 1", "$k=1$"))
    for (name, e), s in zip(energy.items(), ("C0-", "C1-", "C0:", "C1:")):
        ax[1].semilogy(fam.chi, np.maximum(e, 1e-12), s, label=name)
    for a in ax:
        a.axvspan(0.96, 1.20, color="0.92"); a.axvspan(1.8, 2.4, color="0.92"); a.set_xlabel(r"coupling $\chi$")
        a.set_ylim(1e-11, 1e-1); a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
    ax[0].set_ylabel("infidelity"); ax[1].set_ylabel(r"$(E_{\rm eff}-E_0)/N$")
    fig.tight_layout(); bookplot.savefig(fig, 12, "reconstruction")
