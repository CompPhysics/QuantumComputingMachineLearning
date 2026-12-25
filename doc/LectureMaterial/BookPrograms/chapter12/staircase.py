"""Chapter 12, Sec. 12.7: the density-matrix renormalization group as an encoder.

    staircase(A, n, D, K)     grow a block one qubit at a time and keep the D leading
                              eigenvectors of the ensemble-averaged block density matrix,
                              K at the last qubit: isometries V_l and discarded weights
    encode(gates, psi)        apply the staircase; the squared norm of the result is 1 - C
    block_cut(psi, n_block)   coefficient matrix of Eq. (12-blockcut) for one state

Prints Tables 12-staircase and 12-block.  3 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np


def staircase(A, n, D, K):
    """The columns of A satisfy A A^T = rho on n qubits."""
    gates, weights = [], []
    T, d = A, 1                                          # d: dimension of the renormalized block
    for l in range(n):
        T = T.reshape(2 * d, -1)                         # old block and new qubit | environment and label
        w, v = np.linalg.eigh(T @ T.T)                   # rho^(l), Eq. (12-blockrho)
        keep = min(2 * d, K if l == n - 1 else D)
        V = v[:, ::-1][:, :keep]
        gates.append(V); weights.append(float(np.sum(w[::-1][keep:])))
        T, d = V.T @ T, keep
    return gates, np.array(weights)


def encode(gates, psi):
    T = psi
    for V in gates:
        T = V.T @ T.reshape(len(V), -1)
    return T.reshape(gates[-1].shape[1], -1)


def block_cut(psi, n_block):
    return psi.reshape(2 ** n_block, -1)


if __name__ == "__main__":
    from lipkin_family import LipkinFamily, ensemble, spectrum, tail
    from quantum_autoencoder import best_encoder, factors
    fam = LipkinFamily()
    X = fam.states[fam.index("train")]
    lam, _ = spectrum(ensemble(X))
    A = fam.physical() @ factors(X)
    print("Table 12-staircase: trash cost of the staircase on eight qubits")
    print("  D  qubits per gate    C (n_A = 1)   C (n_A = 2)")
    for D in (2, 4, 8):
        row = []
        for K in (2, 4):
            if K > D:
                row.append("     --  "); continue
            gates, eps = staircase(A, 8, D, K)
            C = 1 - np.sum(encode(gates, A) ** 2)
            assert abs(C - eps.sum()) < 1e-12 and eps.sum() >= tail(lam, K) - 1e-12     # Eq. (12-sumweights)
            row.append(f"{eps.sum():.2e}")
        print(f"  {D}  {int(np.log2(D)) + 1:8d}          {row[0]}      {row[1]}")
    print(f"  bound                {tail(lam, 2):.2e}      {tail(lam, 4):.2e}")
    gates, eps = staircase(A, 8, 8, 2)
    print("largest weight discarded before the last qubit at D = 8:", f"{np.abs(eps[:-1]).max():.0e}")

    psi = fam.physical() @ fam.states[40]                # chi = 1.2
    C4 = block_cut(psi, 4)
    s2 = np.linalg.svd(C4, compute_uv=False) ** 2
    print(f"\nTable 12-block: ground state at chi = {fam.chi[40]:.1f}, four qubits against four")
    print("n_A   K   discarded weight   trained trash cost (best of four)   infidelity after projection")
    for n_A in (1, 2):
        qae, theta, costs, _ = best_encoder(C4, n_A, 6, steps=1000)
        W = qae.isometry(theta)
        proj = W @ (W.T @ C4)
        overlap = np.sum(proj * C4) ** 2 / np.sum(proj ** 2)
        print(f" {n_A}    {qae.K}   {tail(s2, qae.K):.4e}         {costs.min():.4e}                         {1 - overlap:.4e}")
        assert abs((1 - overlap) - costs.min()) < 1e-10
