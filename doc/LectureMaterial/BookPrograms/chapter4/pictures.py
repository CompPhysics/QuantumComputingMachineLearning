"""Chapter 4, Sec. 4.2: the Schroedinger, Heisenberg and interaction pictures.

The pairing model with four levels and two pairs (one qubit per level,
H = H_0 + V with the coupling g = 1 of Sec. 4.9) is used to check, with
numbers, the statements of the section:

* the time-development operator of the interaction picture,
  U_I(t, t0) = exp(i H_0 t) exp(-i H (t - t0)) exp(-i H_0 t0), Eq. (4.uinteraction):
  unitarity, the group property, the inverse, and the equation of motion
  i dU_I/dt = V_I(t) U_I, Eq. (4.interactioneom);
* the same expectation value in the three pictures, Eq. (4.samevalue);
* the Dyson series, Eq. (4.dyson): the error and the loss of unitarity of the
  series truncated at order K, and the number of terms needed in the
  Schroedinger and in the interaction picture (Table 4.dyson);
* the adiabatic switching of Gell-Mann and Low, Eq. (4.switching): the state
  U_eps(0, -infinity)|Phi_0> against the exact ground state, its phase, which
  diverges as 1/eps, and the energy shift of Eq. (4.gellmannlow)
  (Table 4.switching, Fig. 4.pictures).

About twenty seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from math import factorial
import gates as G
from product_formulas import propagator, comm, norm, site_operator
from adiabatic import pairing_pieces, sector
from bookplot import savefig, plt


# ------------------------------------------------------------- the pictures
def interaction_picture(O, H0, t):
    """O_I(t) = exp(i H_0 t) O exp(-i H_0 t), Eq. (4.ointeraction)."""
    W = propagator(H0, t)
    return W.conj().T @ O @ W


def heisenberg_picture(O, H, t):
    """O_H(t) = exp(i H t) O exp(-i H t), Eq. (4.heisenberg)."""
    return interaction_picture(O, H, t)


def interaction_propagator(H0, H, t, t0=0.0):
    """U_I(t, t0) = exp(i H_0 t) exp(-i H (t - t0)) exp(-i H_0 t0), Eq. (4.uinteraction)."""
    return propagator(H0, -t) @ propagator(H, t - t0) @ propagator(H0, t0)


def half_width(H):
    """|| H - c || minimized over the constant c: half the width of the spectrum."""
    w = np.linalg.eigvalsh(H)
    return (w[-1] - w[0]) / 2


# ---------------------------------------------------------- the Dyson series
def dyson_terms(H0, V, t, K, steps=2000):
    """The terms D_0, ..., D_K of the Dyson series of U_I(t, 0), Eq. (4.dyson).

    They obey dD_n/dt = -i V_I(t) D_{n-1}(t) with D_0 = 1 and D_n(0) = 0, and
    the K equations are integrated together with the Runge-Kutta rule of
    fourth order."""
    d = H0.shape[0]
    D = np.zeros((K + 1, d, d), dtype=complex)
    D[0] = np.eye(d)
    h = t / steps

    def rhs(VI, D):
        out = np.zeros_like(D)
        out[1:] = -1j * VI @ D[:-1]
        return out

    VI = interaction_picture(V, H0, 0.0)
    for k in range(steps):
        Vm = interaction_picture(V, H0, (k + 0.5) * h)
        Ve = interaction_picture(V, H0, (k + 1.0) * h)
        k1 = rhs(VI, D)
        k2 = rhs(Vm, D + h / 2 * k1)
        k3 = rhs(Vm, D + h / 2 * k2)
        k4 = rhs(Ve, D + h * k3)
        D = D + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        VI = Ve
    return D


def taylor_terms(H, t, K):
    """The terms (-i H t)^n / n! of the exponential series, n = 0, ..., K."""
    out = [np.eye(H.shape[0], dtype=complex)]
    for n in range(1, K + 1):
        out.append(out[-1] @ (-1j * t * H) / n)
    return np.array(out)


def terms_needed(terms, exact, eps):
    """Smallest K with || sum_{n <= K} terms[n] - exact || <= eps."""
    partial = np.cumsum(terms, axis=0)
    for K in range(len(terms)):
        if norm(partial[K] - exact) <= eps:
            return K
    return None


# ------------------------------------------------- the adiabatic switching
def switch_on(H0, V, phi0, eps, cutoff=30.0, dt=0.05):
    """U_eps(0, -infinity)|Phi_0> for H_eps(t) = H_0 + exp(-eps |t|) V, Eq. (4.switching).

    The evolution starts at t0 = -cutoff/eps, where the interaction is
    exp(-cutoff) times its full strength, and uses the commutator-free rule of
    fourth order, Eq. (4.cf4).  H_0 is shifted by the energy W_0 of Phi_0, so
    that the state returned is the state of the interaction picture at t = 0,
    where the pictures coincide."""
    W0 = np.vdot(phi0, H0 @ phi0).real
    K0 = H0 - W0 * np.eye(H0.shape[0])
    steps = int(np.ceil(cutoff / eps / dt))
    h = cutoff / eps / steps
    a, b = (3 - 2 * np.sqrt(3)) / 12, (3 + 2 * np.sqrt(3)) / 12
    psi = phi0.astype(complex)
    for k in range(steps):
        t = -cutoff / eps + k * h
        f1 = np.exp(eps * (t + (0.5 - np.sqrt(3) / 6) * h))
        f2 = np.exp(eps * (t + (0.5 + np.sqrt(3) / 6) * h))
        psi = propagator(K0 + 2 * (b * f1 + a * f2) * V, h / 2) @ psi
        psi = propagator(K0 + 2 * (a * f1 + b * f2) * V, h / 2) @ psi
    return psi


def adiabatic_phase_integral(H0, V, phi0, points=64):
    """int_0^1 [E_0(s) - W_0] ds / s for the ground-state energy E_0(s) of
    H_0 + s V: the phase of U_eps(0, -infinity)|Phi_0> is minus this over eps."""
    W0 = np.vdot(phi0, H0 @ phi0).real
    x, w = np.polynomial.legendre.leggauss(points)
    s = (x + 1) / 2
    E = np.array([np.linalg.eigvalsh(H0 + si * V)[0] for si in s])
    return float(np.sum(w / 2 * (E - W0) / s))


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    H0full, pieces = pairing_pieces(4, 1.0)
    idx = sector(4, 2)
    cut = np.ix_(idx, idx)
    H0, V = H0full[cut].real, sum(pieces)[cut].real          # the two-pair sector, six states
    H = H0 + V
    labels = [format(i, "04b") for i in idx]
    phi0 = np.zeros(6); phi0[labels.index("1100")] = 1.0
    E, vecs = np.linalg.eigh(H)
    print(f"=== Pairing model, L = 4, two pairs, g = 1: sector of dimension {len(idx)}, E_0 = {E[0]:.8f}, "
          f"reference |1100> with W_0 = {phi0 @ H0 @ phi0:.1f} and overlap {abs(vecs[:, 0] @ phi0) ** 2:.4f}")
    print(f"    half width of the spectrum: H {half_width(H):.4f}, H_0 {half_width(H0):.4f}, V {half_width(V):.4f}")

    # ----------------------------------------- the time-development operator
    print("\n=== The time-development operator of the interaction picture, Eq. (4.uinteraction)")
    t, t1, t0 = 1.7, 0.6, -0.4
    U = interaction_propagator(H0, H, t, t0)
    checks = {
        "unitarity  || U^+ U - 1 ||": norm(U.conj().T @ U - np.eye(6)),
        "group      || U(t,t1) U(t1,t0) - U(t,t0) ||": norm(interaction_propagator(H0, H, t, t1) @ interaction_propagator(H0, H, t1, t0) - U),
        "inverse    || U(t,t0)^+ - U(t0,t) ||": norm(U.conj().T - interaction_propagator(H0, H, t0, t)),
    }
    for name, value in checks.items():
        print(f"    {name:48s} {value:.1e}")
        assert value < 1e-12
    shifted = norm(interaction_propagator(H0, H, t + 1.0, t0 + 1.0) - U)
    print(f"    U_I depends on both times, not on their difference: || U_I(t+1, t0+1) - U_I(t, t0) || = {shifted:.3f}")
    # the equation of motion, by a centered difference
    h = 1e-4
    dU = (interaction_propagator(H0, H, t + h, t0) - interaction_propagator(H0, H, t - h, t0)) / (2 * h)
    eom = norm(1j * dU - interaction_picture(V, H0, t) @ U)
    print(f"    i dU_I/dt = V_I(t) U_I, centered difference with h = {h}: defect {eom:.1e}")
    assert eom < 1e-6
    VI = interaction_picture(V, H0, t)
    print(f"    V_I(t) has the norm of V at all times: {norm(VI):.6f} and {norm(V):.6f}; "
          f"matrix element <1010|V_I(t)|1100> = {VI[labels.index('1010'), labels.index('1100')]:.4f} "
          f"= -g/2 exp(2 i xi t) = {-0.5 * np.exp(2j * t):.4f}")

    # a bond of V_I on the qubits, Eq. (4.vinteraction), on the full register
    Vfull = sum(pieces)
    VIfull = interaction_picture(Vfull, H0full, t)
    bond_sum = np.diag(np.diag(Vfull)).astype(complex)
    for p in range(4):
        for q in range(p + 1, 4):
            phi = (2.0 * q - 2.0 * p) * t                     # (E_q - E_p) t with E_p = 2 xi p
            Rz = propagator(site_operator(G.Z, q, 4), phi / 2)
            XX, YY = site_operator(G.X, p, 4) @ site_operator(G.X, q, 4), site_operator(G.Y, p, 4) @ site_operator(G.Y, q, 4)
            XY, YX = site_operator(G.X, p, 4) @ site_operator(G.Y, q, 4), site_operator(G.Y, p, 4) @ site_operator(G.X, q, 4)
            bond = -0.25 * (np.cos(phi) * (XX + YY) + np.sin(phi) * (XY - YX))
            assert np.allclose(bond, -0.25 * Rz @ (XX + YY) @ Rz.conj().T)
            bond_sum = bond_sum + bond
    assert np.allclose(bond_sum, VIfull)
    print("    on every bond V_I(t) = -(g/4)[cos(phi)(XX + YY) + sin(phi)(XY - YX)] = -(g/4) R_z(phi)(XX + YY)R_z(-phi), "
          "phi = (E_q - E_p) t: checked")

    # ------------------------------------------ one number in three pictures
    print("\n=== The occupation of the highest level from |1100> in the three pictures, Eq. (4.samevalue)")
    n3 = site_operator((G.I - G.Z) / 2, 3, 4)[cut].real
    print(f"{'t':>6s} {'Schroedinger':>13s} {'Heisenberg':>13s} {'interaction':>13s}")
    occupation = {}
    for t in (0.5, 1.0, 2.0, 4.0, 8.0):
        psiS = propagator(H, t) @ phi0
        psiI = interaction_propagator(H0, H, t) @ phi0
        values = [np.vdot(psiS, n3 @ psiS).real,
                  np.vdot(phi0, heisenberg_picture(n3, H, t) @ phi0).real,
                  np.vdot(psiI, interaction_picture(n3, H0, t) @ psiI).real]
        occupation[t] = values[0]
        print(f"{t:6.2f} " + " ".join(f"{v:13.8f}" for v in values))
        assert max(values) - min(values) < 1e-12
    # Heisenberg equation of motion and a conserved quantity
    t = 1.3
    OH = heisenberg_picture(n3, H, t)
    dO = (heisenberg_picture(n3, H, t + h) - heisenberg_picture(n3, H, t - h)) / (2 * h)
    print(f"    Heisenberg equation i dO_H/dt = [O_H, H]: defect {norm(1j * dO - comm(OH, H)):.1e}")
    assert norm(1j * dO - comm(OH, H)) < 1e-6
    number = sum(site_operator((G.I - G.Z) / 2, p, 4) for p in range(4))
    Hfull = H0full + sum(pieces)
    drift = norm(heisenberg_picture(number, Hfull, t) - number)
    print(f"    the number of pairs commutes with H and does not move in the Heisenberg picture: {drift:.1e}")
    assert drift < 1e-12

    # ------------------------------------------------------ the Dyson series
    print("\n=== The Dyson series of U_I(t, 0) truncated at order K (Table 4.dyson)")
    Kmax = 30
    dyson = {}
    w = half_width(V)
    c = (np.linalg.eigvalsh(V)[0] + np.linalg.eigvalsh(V)[-1]) / 2
    Vc = V - c * np.eye(6)                                    # a constant in V is a global phase
    print(f"    V - c with c = {c:.4f}, the middle of the spectrum of V: || V - c || = {norm(Vc):.4f}")
    print(f"{'t':>5s} {'K':>3s} {'error':>10s} {'|| U_K^+ U_K - 1 ||':>20s} {'(||V - c|| t)^(K+1)/(K+1)!':>28s}")
    for t in (0.5, 1.0, 2.0, 4.0):
        exact = np.exp(1j * c * t) * interaction_propagator(H0, H, t)
        D = dyson_terms(H0, Vc, t, Kmax, steps=int(1000 * max(t, 1.0)))
        partial = np.cumsum(D, axis=0)
        assert norm(partial[Kmax] - exact) < 1e-8                     # the series converges for every t
        dyson[t] = [(norm(partial[K] - exact), norm(partial[K].conj().T @ partial[K] - np.eye(6))) for K in range(Kmax + 1)]
        for K in (1, 2, 4, 6, 8, 12):
            e, u = dyson[t][K]
            print(f"{t:5.1f} {K:3d} {e:10.2e} {u:20.2e} {(w * t) ** (K + 1) / factorial(K + 1):28.2e}")
            assert e <= (w * t) ** (K + 1) / factorial(K + 1) * np.exp(w * t) + 1e-9
    print("Number of terms for an error of 1e-6: the exponential series of H - c in the Schroedinger picture and the")
    print("Dyson series of V - c in the interaction picture (c: the middle of the spectrum, a global phase)")
    needed = {}
    for t in (0.5, 1.0, 2.0, 4.0):
        cH = (E[0] + E[-1]) / 2
        nS = terms_needed(taylor_terms(H - cH * np.eye(6), t, 80), np.exp(1j * cH * t) * propagator(H, t), 1e-6)
        D = dyson_terms(H0, Vc, t, 60, steps=int(1000 * max(t, 1.0)))
        nI = terms_needed(D, np.exp(1j * c * t) * interaction_propagator(H0, H, t), 1e-6)
        needed[t] = (nS, nI)
        print(f"    t = {t:3.1f}: Schroedinger {nS:3d} (half width times t = {half_width(H) * t:5.2f}), "
              f"interaction {nI:3d} (half width times t = {w * t:5.2f})")

    # ------------------------------------------------ adiabatic switching
    print("\n=== Adiabatic switching H_0 + exp(-eps |t|) V from t = -infinity to 0 (Table 4.switching)")
    integral = adiabatic_phase_integral(H0, V, phi0)
    shift = E[0] - phi0 @ H0 @ phi0
    print(f"    E_0 - W_0 = {shift:.8f}; int_0^1 (E_0(s) - W_0) ds/s = {integral:.8f}")
    print(f"{'eps':>7s} {'infidelity':>11s} {'ratio/eps^2':>12s} {'phase + integral/eps':>21s} {'Gell-Mann-Low shift':>20s} {'error':>10s}")
    switching = []
    for eps in (0.8, 0.4, 0.2, 0.1, 0.05, 0.025):
        psi = switch_on(H0, V, phi0, eps)
        amp = np.vdot(vecs[:, 0], psi)
        infid = 1 - abs(amp) ** 2
        overlap = np.vdot(phi0, psi)
        residual = np.angle(overlap * np.exp(1j * integral / eps))
        gml = (np.vdot(phi0, V @ psi) / overlap).real
        switching.append((eps, infid, residual, gml))
        print(f"{eps:7.3f} {infid:11.3e} {infid / eps ** 2:12.4f} {residual:21.5f} {gml:20.8f} {gml - shift:10.2e}")
    assert switching[-1][1] < 1e-4 and abs(switching[-1][3] - shift) < 1e-3
    # the leading infidelity from first-order adiabatic perturbation theory at the end of the switching
    lead = sum(abs(vecs[:, n] @ V @ vecs[:, 0]) ** 2 / (E[n] - E[0]) ** 4 for n in range(1, 6))
    print(f"    perturbation theory: infidelity = eps^2 sum_n |<n|V|0>|^2/(E_n - E_0)^4 = {lead:.4f} eps^2")
    # convergence of the cutoff
    ref = switch_on(H0, V, phi0, 0.2, cutoff=40.0, dt=0.025)
    print(f"    eps = 0.2: cutoff 30, dt = 0.05 against cutoff 40, dt = 0.025: states differ by "
          f"{np.linalg.norm(ref * np.exp(-1j * np.angle(np.vdot(switch_on(H0, V, phi0, 0.2), ref))) - switch_on(H0, V, phi0, 0.2)):.1e} up to a phase")

    # ----------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))
    ts = np.linspace(0, 8, 321)
    occ = [np.vdot(propagator(H, t) @ phi0, n3 @ (propagator(H, t) @ phi0)).real for t in ts]
    ax[0].plot(ts, occ, "C0-")
    ax[0].set_xlabel("$t$"); ax[0].set_ylabel(r"$\langle n_3\rangle$")
    ax[0].set_title("occupation of the highest level", fontsize=10)
    for t, style in zip((1.0, 2.0, 4.0), ("C0o-", "C1s-", "C2^-")):
        Ks = np.arange(0, 25)
        ax[1].semilogy(Ks, [max(dyson[t][K][0], 1e-16) for K in Ks], style, ms=3, lw=1, label=f"$t={t:g}$")
        ax[1].semilogy(Ks, [max(dyson[t][K][1], 1e-16) for K in Ks], style[:2] + ":", lw=1)
    ax[1].set_ylim(1e-10, 1e3)
    ax[1].set_xlabel("order $K$ of the truncation"); ax[1].set_ylabel("error")
    ax[1].set_title("Dyson series", fontsize=10); ax[1].legend(fontsize=8)
    eps_values = np.array([s[0] for s in switching])
    ax[2].loglog(eps_values, [s[1] for s in switching], "C0o-", ms=4, label="infidelity")
    ax[2].loglog(eps_values, [abs(s[3] - shift) for s in switching], "C1s-", ms=4, label="error of the shift")
    ax[2].loglog(eps_values, lead * eps_values ** 2, "k:", lw=1, label=r"$\propto\epsilon^2$")
    ax[2].set_xticks([0.025, 0.1, 0.4]); ax[2].set_xticklabels(["0.025", "0.1", "0.4"]); ax[2].minorticks_off()
    ax[2].set_xlabel(r"switching rate $\epsilon$"); ax[2].set_title("adiabatic switching", fontsize=10)
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "pictures"))
