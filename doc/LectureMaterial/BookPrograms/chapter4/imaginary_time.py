"""Chapter 4, Sec. 4.10: imaginary-time evolution.

exp(-tau H)|psi> / norm converges to the lowest eigenstate on which |psi> has
weight, at a rate set by the gap (Eq. 4.itedecay).  The operator is not
unitary; one way to apply it on a quantum computer is to embed
A = exp(-tau (H - E_min)) in a unitary on one more qubit and to postselect
the ancilla (Eq. 4.dilation), which succeeds with probability ||A psi||^2.

The program uses the pairing model with four levels and two pairs
(Eq. 3.jwpairingcompact, g = 1) and the reference |1100>:

* energy and infidelity against tau, with the decay rate compared with twice
  the gap (Table 4.ite, left panel of Fig. 4.imaginary);
* the dilation on five qubits against the direct calculation, and the
  success probability for E_min = E_0 and for the bound E_min = h_I - Lambda
  (Table 4.ite, right panel);
* product formulas in imaginary time: the bias of the converged energy
  against the step for the first and the second order (Table 4.itetrotter);
* the amplification of round-off components outside the two-pair sector when
  the evolution is run on the whole register.

About five seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from statevector import StateVector
from models import PairingModel
from mapped_models import compact_pairing
from product_formulas import formula_sequence
from adiabatic import pairing_pieces, sector
from bookplot import savefig, plt


def expm_real(H, tau):
    """exp(-tau H) for Hermitian H."""
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-tau * w)) @ V.conj().T


def dilation(A):
    """The unitary [[A, B], [B, -A]] with B = sqrt(1 - A^2) for Hermitian 0 <= A <= 1 (Eq. 4.dilation)."""
    w, V = np.linalg.eigh(A)
    if w.min() < -1e-12 or w.max() > 1 + 1e-12:
        raise ValueError("the eigenvalues of A must lie in [0, 1]")
    B = (V * np.sqrt(np.clip(1 - w ** 2, 0, None))) @ V.conj().T
    return np.block([[A, B], [B, -A]])


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    L = 4
    Hp = compact_pairing(PairingModel(L, g=1.0))
    H = Hp.matrix().real
    idx = sector(L, 2)
    Es, Us = np.linalg.eigh(H[np.ix_(idx, idx)])
    ref = np.zeros(2 ** L); ref[int("1100", 2)] = 1.0
    p = np.abs(Us.T @ ref[idx]) ** 2
    print("=== Pairing model, L = 4, two pairs, g = 1: eigenvalues of the sector and weights of |1100>")
    for e, w in zip(Es, p):
        print(f"   E = {e:10.6f}   p = {w:.6f}")
    E0 = Es[0]
    excited = [e for e, w in zip(Es, p) if w > 1e-12][1]
    hI = Hp.terms.get("I" * L, 0.0).real
    lam = sum(abs(c) for k, c in Hp.terms.items() if set(k) != {"I"})
    Ebound = hI - lam
    print(f"lowest excited state with weight in the reference: {excited:.6f}, gap {excited - E0:.6f}; "
          f"h_I = {hI:.4f}, Lambda = {lam:.4f}, lower bound h_I - Lambda = {Ebound:.4f} (E_0 = {E0:.6f})")

    # --------------------------------------------------- convergence in tau
    print("\n=== Imaginary-time evolution from |1100> (Table 4.ite)")
    print(f"{'tau':>5s} {'E(tau) - E0':>13s} {'infidelity':>12s} {'P, E_min = E0':>14s} {'P, E_min = bound':>17s}")
    taus = [0, 0.5, 1, 2, 3, 4, 6, 8]
    target = np.zeros(2 ** L); target[idx] = Us[:, 0]
    rows = {}
    for tau in taus:
        phi = expm_real(H, tau) @ ref
        norm2 = phi @ phi
        psi = phi / np.sqrt(norm2)
        rows[tau] = (psi @ H @ psi - E0, 1 - (target @ psi) ** 2, norm2 * np.exp(2 * tau * E0), norm2 * np.exp(2 * tau * Ebound))
        print(f"{tau:5.1f} {rows[tau][0]:13.3e} {rows[tau][1]:12.3e} {rows[tau][2]:14.6f} {rows[tau][3]:17.3e}")
    rate = -np.log(rows[6][0] / rows[4][0]) / 2
    print(f"decay rate of E(tau) - E0 between tau = 4 and 6: {rate:.4f}; twice the gap: {2 * (excited - E0):.4f}")
    print(f"success probability for E_min = E0 tends to the weight of the ground state, {p[0]:.6f}")

    # ----------------------------------------------------- the dilation
    tau = 1.0
    A = expm_real(H - Ebound * np.eye(2 ** L), tau)
    W = dilation(A)
    assert np.allclose(W @ W.T, np.eye(2 ** (L + 1)))
    sv = StateVector(L + 1, np.kron([1.0, 0.0], ref).astype(complex))
    sv.apply(W, list(range(L + 1)))
    p0 = sv.marginal(0)[0]
    post = sv.psi[:2 ** L] / np.sqrt(p0)
    direct = A @ ref
    print(f"\n=== Dilation at tau = {tau}: P(ancilla = 0) = {p0:.6e}, ||A psi||^2 = {direct @ direct:.6e}; "
          f"overlap of the postselected state with A psi/||A psi||: {abs(np.vdot(post, direct / np.linalg.norm(direct))):.12f}")
    assert abs(p0 - direct @ direct) < 1e-12
    # m short steps, each postselected, have the same total probability as one long step
    m, prob, psi = 8, 1.0, ref.copy()
    Astep = expm_real(H - Ebound * np.eye(2 ** L), tau / m)
    for _ in range(m):
        phi = Astep @ psi
        prob *= phi @ phi
        psi = phi / np.linalg.norm(phi)
    print(f"{m} postselected steps of tau/{m}: total probability {prob:.6e}")

    # --------------------------------------- product formulas in imaginary time
    print("\n=== Product formulas for exp(-tau H): converged energy minus E0 (Table 4.itetrotter)")
    H0, pieces = pairing_pieces(L, 1.0)
    terms = [H0.real + pieces[0].real] + [P.real for P in pieces[1:]]
    assert np.allclose(sum(terms), H)
    sub = np.ix_(idx, idx)
    assert all(np.allclose(T[np.ix_(idx, [k for k in range(2 ** L) if k not in idx])], 0) for T in terms)   # every piece conserves the number of pairs
    print(f"{'dtau':>6s} {'order 1':>12s} {'order 2':>12s}")
    bias = {}
    for dtau in (0.4, 0.2, 0.1, 0.05):
        row = []
        for order in (1, 2):
            step = np.eye(len(idx))
            for j_, c in formula_sequence(len(terms), order):
                step = expm_real(terms[j_][sub], c * dtau) @ step
            psi = ref[idx].copy()
            for _ in range(int(round(20.0 / dtau))):
                psi = step @ psi
                psi /= np.linalg.norm(psi)
            row.append(psi @ H[sub] @ psi - E0)
        bias[dtau] = row
        print(f"{dtau:6.2f} {row[0]:12.3e} {row[1]:12.3e}")

    # ------------------------- imaginary time amplifies what a symmetry forbids
    Eall, Uall = np.linalg.eigh(H)
    pairs = [bin(k).count("1") for k in range(2 ** L)]
    n_low = float(np.sum(np.abs(Uall[:, 0]) ** 2 * np.array(pairs)))
    print(f"\n=== Lowest eigenvalue of the whole register: {Eall[0]:.6f} with {n_low:.0f} pair(s); E_0 of the two-pair sector lies {E0 - Eall[0]:.6f} above it")
    step = expm_real(H, 0.1)
    psi = ref.copy()
    print(f"{'tau':>5s} {'E(tau) - E0':>13s} {'weight outside the sector':>27s}")
    outside = np.array([k not in idx for k in range(2 ** L)])
    for k in range(1, 401):
        psi = step @ psi
        psi /= np.linalg.norm(psi)
        if k in (100, 200, 250, 300, 400):
            print(f"{0.1 * k:5.0f} {psi @ H @ psi - E0:13.3e} {np.sum(psi[outside] ** 2):27.3e}")

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    tt = np.linspace(0, 8, 161)
    dE, inf, Pb, Pw = [], [], [], []
    for tau in tt:
        phi = expm_real(H, tau) @ ref
        n2 = phi @ phi; psi = phi / np.sqrt(n2)
        dE.append(psi @ H @ psi - E0); inf.append(1 - (target @ psi) ** 2)
        Pb.append(n2 * np.exp(2 * tau * E0)); Pw.append(n2 * np.exp(2 * tau * Ebound))
    ax[0].semilogy(tt, dE, "k-", label=r"$E(\tau)-E_0$")
    ax[0].semilogy(tt, inf, "C0--", label="infidelity")
    ax[0].semilogy(tt, dE[40] * np.exp(-2 * (excited - E0) * (tt - tt[40])), "k:", lw=1, label=r"$\propto e^{-2\Delta\tau}$")
    ax[0].set_xlabel(r"$\tau$"); ax[0].legend(fontsize=8); ax[0].set_title("pairing model, $L=4$, from $|1100\\rangle$", fontsize=10)
    ax[1].semilogy(tt, Pb, "k-", label=r"$E_{\min}=E_0$")
    ax[1].semilogy(tt, Pw, "C1--", label=r"$E_{\min}=h_I-\Lambda$")
    ax[1].set_xlabel(r"$\tau$"); ax[1].set_ylabel("success probability"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "imaginary"))
