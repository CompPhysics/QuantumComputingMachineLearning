"""Chapter 4, Sec. 4.8: time-dependent Hamiltonians and adiabatic state preparation.

The pairing model with four levels and two pairs in the one-qubit-per-level
encoding (Eq. 3.jwpairingcompact) is taken from g = 0, where the ground state
is the basis state |1100>, to g = 1 along H(s) = H_0 + s V:

* the gap of the two-pair sector along the path;
* the time-ordered exponential by the midpoint rule, Eq. (4.midpoint), and the
  infidelity of the final state for a linear and a smooth schedule against
  the total time T (Table 4.adiabatic, Fig. 4.adiabatic);
* the same evolution as a circuit: second-order product formula of the
  midpoint Hamiltonian, with the number of steps and CNOT gates (Table
  4.adiabaticcircuit);
* a sudden switch (T -> 0) for comparison: the overlap of the reference.

About fifteen seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from models import PairingModel
from mapped_models import compact_pairing
from product_formulas import ProductFormula, propagator, bond_operator, site_operator
from bookplot import savefig, plt


def pairing_pieces(L=4, g=1.0, xi=1.0):
    """The compact pairing Hamiltonian as H_0 + g V, with V split into its
    diagonal part and the three perfect matchings of the pair transfers.

    Returns (H0, [Vdiag, V1, V2, V3]): all matrices on L qubits."""
    H0 = compact_pairing(PairingModel(L, g=0.0, xi=xi)).matrix()
    H1 = compact_pairing(PairingModel(L, g=1.0, xi=xi)).matrix()
    V = H1 - H0
    Vdiag = np.diag(np.diag(V))
    matchings = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]
    Vm = [sum(-0.25 * (bond_operator(G.X, p, q, L) + bond_operator(G.Y, p, q, L)) for p, q in m) for m in matchings]
    assert L == 4 and np.allclose(V, Vdiag + sum(Vm))
    return H0, [Vdiag] + Vm


def sector(L, n_pairs):
    """Indices of the basis states with n_pairs ones."""
    return [i for i in range(2 ** L) if bin(i).count("1") == n_pairs]


def linear(x):
    return x


def smooth(x):
    """s = sin^2(pi x/2): zero slope at both ends."""
    return np.sin(np.pi * x / 2) ** 2


def evolve(H0, V, psi, T, steps, schedule):
    """Midpoint rule for the time-ordered exponential, Eq. (4.midpoint)."""
    dt = T / steps
    for k in range(steps):
        s = schedule((k + 0.5) / steps)
        psi = propagator(H0 + s * V, dt) @ psi
    return psi


def evolve_circuit(H0, pieces, psi, T, steps, schedule):
    """The same with every step replaced by the second-order product formula
    of the pieces of the midpoint Hamiltonian."""
    dt = T / steps
    for k in range(steps):
        s = schedule((k + 0.5) / steps)
        pf = ProductFormula([H0 + s * pieces[0]] + [s * P for P in pieces[1:]], 2)
        psi = pf.step(dt) @ psi
    return psi


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    L, g = 4, 1.0
    H0, pieces = pairing_pieces(L, g)
    V = g * sum(pieces)
    idx = sector(L, 2)
    ref = np.zeros(2 ** L, dtype=complex); ref[int("1100", 2)] = 1.0
    w, U = np.linalg.eigh((H0 + V)[np.ix_(idx, idx)])
    target = np.zeros(2 ** L, dtype=complex); target[idx] = U[:, 0]
    print(f"=== Pairing model, L = {L}, two pairs: E_0(g = 0) = {np.linalg.eigvalsh(H0[np.ix_(idx, idx)])[0]:.6f}, "
          f"E_0(g = {g:g}) = {w[0]:.8f}, overlap of |1100> with the target {abs(np.vdot(target, ref)) ** 2:.6f}")
    ss = np.linspace(0, 1, 201)
    gaps = []
    for s in ss:
        e = np.linalg.eigvalsh((H0 + s * V)[np.ix_(idx, idx)])
        gaps.append(e[1] - e[0])
    print(f"gap of the two-pair sector along the path: {gaps[0]:.4f} at s = 0, {gaps[-1]:.4f} at s = 1, "
          f"minimum {min(gaps):.4f} at s = {ss[int(np.argmin(gaps))]:.2f}")

    # ------------------------------------------------- infidelity against T
    print("\n=== Infidelity 1 - |<target|psi(T)>|^2 (Table 4.adiabatic)")
    print(f"{'T':>6s} {'linear':>12s} {'smooth':>12s}")
    Ts = [1, 2, 5, 10, 20, 40, 80]
    table = {}
    for T in Ts:
        steps = max(200, int(40 * T))
        row = [1 - abs(np.vdot(target, evolve(H0, V, ref, T, steps, f))) ** 2 for f in (linear, smooth)]
        table[T] = row
        print(f"{T:6d} {row[0]:12.3e} {row[1]:12.3e}")
    # convergence of the midpoint rule itself
    T = 20
    conv = [1 - abs(np.vdot(target, evolve(H0, V, ref, T, steps, smooth))) ** 2 for steps in (100, 200, 400, 800)]
    print(f"midpoint rule at T = {T}, smooth schedule, 100/200/400/800 steps: " + ", ".join(f"{c:.6e}" for c in conv))

    # ------------------------------------------------------ as a circuit
    print("\n=== The smooth schedule as a circuit of second-order steps (Table 4.adiabaticcircuit)")
    # one step: diagonal layer (single-qubit R_z), then the three matchings, two bonds each, three CNOTs per bond;
    # the sequence diag/2, M1/2, M2/2, M3, M2/2, M1/2, diag/2 applies five matchings
    cnots_per_step = 5 * 2 * 3
    print(f"{'T':>4s} {'steps':>6s} {'dt':>7s} {'infidelity':>12s} {'CNOTs':>7s} {'continuous':>12s}")
    circ = {}
    for T in (5, 20):
        cont = 1 - abs(np.vdot(target, evolve(H0, V, ref, T, 40 * T, smooth))) ** 2
        for steps in ((10, 20, 40, 80) if T == 5 else (40, 80, 160, 320)):
            psi = evolve_circuit(H0, pieces, ref, T, steps, smooth)
            circ[(T, steps)] = 1 - abs(np.vdot(target, psi)) ** 2
            assert abs(np.vdot(psi, psi) - 1) < 1e-10
            print(f"{T:4d} {steps:6d} {T / steps:7.4f} {circ[(T, steps)]:12.3e} {steps * cnots_per_step:7d} {cont:12.3e}")
    number = sum(site_operator((G.I - G.Z) / 2, q, L) for q in range(L))
    print(f"number of pairs in the final state: {np.vdot(psi, number @ psi).real:.10f}")

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    ax[0].plot(ss, gaps, "k-")
    ax[0].set_xlabel("$s$"); ax[0].set_ylabel("gap $E_1(s)-E_0(s)$"); ax[0].set_title("pairing model, $L=4$, two pairs", fontsize=10)
    ax[0].set_ylim(0, 1.05 * max(gaps))
    TT = np.unique(np.round(np.logspace(0, np.log10(80), 60), 2))
    for f, style, lab in ((linear, "C0-", "linear schedule"), (smooth, "C1-", r"$s=\sin^2(\pi t/2T)$")):
        inf = [1 - abs(np.vdot(target, evolve(H0, V, ref, T_, max(200, int(40 * T_)), f))) ** 2 for T_ in TT]
        ax[1].loglog(TT, inf, style, lw=1.2, label=lab)
    ax[1].loglog(TT, 0.2 / TT ** 2, "k:", lw=1, label="$\\propto 1/T^2$")
    ax[1].set_xlabel("total time $T$"); ax[1].set_ylabel("infidelity"); ax[1].legend(fontsize=8)
    ax[1].set_ylim(1e-12, 1)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "adiabatic"))
