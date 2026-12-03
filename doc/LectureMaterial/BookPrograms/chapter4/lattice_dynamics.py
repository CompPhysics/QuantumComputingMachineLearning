"""Chapter 4, Sec. 4.5: real-time dynamics of two spin chains with product formulas.

* Quench of the transverse-field Ising chain (n = 8, J = h = 1) from the
  ferromagnetic product state |00...0>: the magnetization per site and the
  Loschmidt echo, exact and from first-, second- and fourth-order steps
  (Table 4.quench, left panel of Fig. 4.dynamics).
* The Heisenberg chain (n = 8, J = 1) from the Neel state |0101...>: the
  staggered magnetization from second-order steps in two splittings, even
  and odd bonds (every factor conserves the total S^z) and XX, YY and ZZ
  parts (the factors do not), with the energy error and the leakage out of
  the S^z = 0 sector (Table 4.conservation, right panel of Fig. 4.dynamics).
* The energy error of the Trotterized evolution over a long time: it
  oscillates but does not grow (the step conserves its own effective
  Hamiltonian).

About ten seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from product_formulas import (ProductFormula, ising_terms, heisenberg_terms, site_operator, propagator)
from bookplot import savefig, plt


def basis_state(bits):
    """|b_0 b_1 ... b_{n-1}> as a vector, qubit 0 leftmost."""
    psi = np.zeros(2 ** len(bits), dtype=complex)
    psi[int("".join(str(b) for b in bits), 2)] = 1.0
    return psi


def expectation(psi, O):
    return np.vdot(psi, O @ psi).real


def trajectory(step, psi0, n_steps, observables):
    """Apply `step` n_steps times; return the expectation values of the
    observables and the overlap with the initial state after every step."""
    psi = psi0.copy()
    out = np.zeros((n_steps + 1, len(observables)))
    echo = np.zeros(n_steps + 1)
    for k in range(n_steps + 1):
        out[k] = [expectation(psi, O) for O in observables]
        echo[k] = abs(np.vdot(psi0, psi)) ** 2
        psi = step @ psi
    return out, echo


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    n = 8
    Z = [site_operator(G.Z, i, n) for i in range(n)]

    # ------------------------------------------------------- Ising quench
    J = h = 1.0
    terms = ising_terms(n, J, h)
    H = sum(terms)
    psi0 = basis_state([0] * n)
    M = sum(Z) / n
    T, dt = 5.0, 0.25
    steps = int(round(T / dt))
    times = dt * np.arange(steps + 1)
    exact, echo = trajectory(propagator(H, dt), psi0, steps, [M, H])
    print(f"=== Ising quench, n = {n}, J = h = 1, from |0...0>; <H> = {exact[0, 1]:.6f}, dt = {dt}, T = {T} (Table 4.quench)")
    print(f"{'t':>5s} {'m_z exact':>10s} {'order 1':>10s} {'order 2':>10s} {'order 4':>10s} {'echo':>10s}")
    traj = {p: trajectory(ProductFormula(terms, p).step(dt), psi0, steps, [M, H]) for p in (1, 2, 4)}
    for k in range(0, steps + 1, 4):
        print(f"{times[k]:5.2f} {exact[k, 0]:10.6f} " + " ".join(f"{traj[p][0][k, 0]:10.6f}" for p in (1, 2, 4)) + f" {echo[k]:10.6f}")
    for p in (1, 2, 4):
        dm = np.abs(traj[p][0][:, 0] - exact[:, 0]).max()
        dE = np.abs(traj[p][0][:, 1] - exact[0, 1]).max()
        de = np.abs(traj[p][1] - echo).max()
        print(f"order {p}: largest error in m_z {dm:.2e}, in the echo {de:.2e}, in the energy {dE:.2e}; "
              f"{ProductFormula(terms, p).exponentials(steps)} exponentials")
    print("the same accuracy in m_z from the second-order formula needs")
    for target, p_ref in ((np.abs(traj[4][0][:, 0] - exact[:, 0]).max(), 4),):
        for dt2 in (0.125, 0.0625, 0.03125, 0.015625):
            s2 = int(round(T / dt2))
            ex2, _ = trajectory(propagator(H, dt2), psi0, s2, [M])
            tr2, _ = trajectory(ProductFormula(terms, 2).step(dt2), psi0, s2, [M])
            err = np.abs(tr2[:, 0] - ex2[:, 0]).max()
            print(f"   dt = {dt2:<8g} error {err:.2e}, {ProductFormula(terms, 2).exponentials(s2)} exponentials")
            if err <= target:
                break

    # --------------------------------------------------- Heisenberg chain
    print(f"\n=== Heisenberg chain, n = {n}, J = 1, from the Neel state (Table 4.conservation)")
    neel = basis_state([i % 2 for i in range(n)])
    Sz = sum(Z) / 2
    Ms = sum((-1) ** i * Z[i] for i in range(n)) / (2 * n)
    Hh = sum(heisenberg_terms(n, 1.0, "evenodd"))
    assert np.allclose(Hh, sum(heisenberg_terms(n, 1.0, "pauli")))
    assert np.allclose(Hh @ Sz, Sz @ Hh)
    E0 = expectation(neel, Hh)
    T = 6.0
    print(f"<H> = {E0:.6f}, <S^z> = {expectation(neel, Sz):.1f}")
    print(f"{'splitting':>10s} {'dt':>6s} {'max |dm_s|':>11s} {'max |dE|':>10s} {'max <(S^z)^2>':>14s}")
    rows = {}
    for split in ("evenodd", "pauli"):
        ht = heisenberg_terms(n, 1.0, split)
        for dt in (0.4, 0.2, 0.1):
            s = int(round(T / dt))
            ex, _ = trajectory(propagator(Hh, dt), neel, s, [Ms])
            tr, _ = trajectory(ProductFormula(ht, 2).step(dt), neel, s, [Ms, Hh, Sz @ Sz])
            rows[(split, dt)] = (np.abs(tr[:, 0] - ex[:, 0]).max(), np.abs(tr[:, 1] - E0).max(), tr[:, 2].max())
            print(f"{split:>10s} {dt:6.2f} {rows[(split, dt)][0]:11.3e} {rows[(split, dt)][1]:10.3e} {rows[(split, dt)][2]:14.3e}")
    # every factor of the even/odd splitting commutes with S^z; those of the Pauli splitting do not
    for split in ("evenodd", "pauli"):
        c = [np.linalg.norm(T_ @ Sz - Sz @ T_, 2) for T_ in heisenberg_terms(n, 1.0, split)]
        print(f"{split}: ||[H_j, S^z]|| = " + ", ".join(f"{x:.3f}" for x in c))

    # ------------------------------------------- long-time energy error
    print("\n=== Energy error over a long time, Ising quench, second order")
    for dt in (0.25, 0.125):
        s = int(round(100.0 / dt))
        tr, _ = trajectory(ProductFormula(terms, 2).step(dt), psi0, s, [H])
        dE = np.abs(tr[:, 0] - tr[0, 0])
        q = s // 4
        print(f"dt = {dt:<6g} max |dE| for t in [0,25], [25,50], [50,75], [75,100]: " + ", ".join(f"{dE[i * q:(i + 1) * q + 1].max():.3e}" for i in range(4)))

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
    dt = 0.25; steps = int(round(5.0 / dt)); times = dt * np.arange(steps + 1)
    fine = 0.02 * np.arange(251)
    exf, echof = trajectory(propagator(H, 0.02), psi0, 250, [M])
    ax[0].plot(fine, exf[:, 0], "k-", lw=1.2, label="exact $m_z$")
    ax[0].plot(fine, echof, "k--", lw=1.0, label="exact echo")
    for p, mk in ((1, "o"), (2, "s"), (4, "^")):
        ax[0].plot(times, traj[p][0][:, 0], mk, ms=4, mfc="none", label=f"order {p}, $\\Delta t={dt}$")
    ax[0].set_xlabel("$t$"); ax[0].set_title(f"Ising chain, $n={n}$, $J=h=1$", fontsize=10); ax[0].legend(fontsize=8)
    exf, _ = trajectory(propagator(Hh, 0.02), neel, 300, [Ms])
    ax[1].plot(0.02 * np.arange(301), exf[:, 0], "k-", lw=1.2, label="exact")
    for split, mk, lab in (("evenodd", "s", "even/odd bonds"), ("pauli", "x", "$XX$, $YY$, $ZZ$")):
        dt2 = 0.4; s = int(round(6.0 / dt2))
        tr, _ = trajectory(ProductFormula(heisenberg_terms(n, 1.0, split), 2).step(dt2), neel, s, [Ms])
        ax[1].plot(dt2 * np.arange(s + 1), tr[:, 0], mk, ms=5, mfc="none", label=f"order 2, {lab}, $\\Delta t={dt2}$")
    ax[1].set_xlabel("$t$"); ax[1].set_ylabel("$m_s$"); ax[1].set_title(f"Heisenberg chain, $n={n}$, Néel state", fontsize=10); ax[1].legend(fontsize=8)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "dynamics"))
