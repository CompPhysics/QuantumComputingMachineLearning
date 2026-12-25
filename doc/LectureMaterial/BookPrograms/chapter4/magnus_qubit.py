"""Chapter 4, Sec. 4.11: the Magnus expansion tested on one qubit.

Small cases in which every statement about time ordering can be checked
against a closed formula:

* two pulses, X then Z and Z then X: the order matters, and the first two
  terms of the Magnus series tell the two orders apart;
* H(t) = f(t) H_0, where the Hamiltonians of different times commute and the
  first term is exact;
* H(t) = Z + t X, for which Omega_2 = T^3 [Z, X]/12, Eq. (4.magnuslinear);
* the Magnus series as the logarithm of the Dyson series,
  Eq. (4.magnusdyson);
* the circularly driven qubit of Eq. (4.drivenqubit), whose propagator is
  known in closed form, Eq. (4.drivenqubitexact): the series on one interval
  (Table 4.magnusqubit), the three integrators of Sec. 4.11.4 against the
  exact propagator, and the rotating frame, an interaction picture in which
  the first Magnus term is exact (Fig. 4.magnusqubit).

Two seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from product_formulas import propagator, comm, norm
from magnus import magnus_series, exp_antihermitian, CF_A, CF_B, SQ3
from bookplot import savefig, plt

X, Y, Z = G.X, G.Y, G.Z


# ----------------------------------------------- integrators for a general H(t)
def step(H, t0, h, rule):
    """One step from t0 to t0 + h for a Hamiltonian given as a function of time:
    the midpoint rule, Eq. (4.midpoint), the Magnus step with one commutator,
    Eq. (4.magnus4), or the commutator-free step, Eq. (4.cf4)."""
    if rule == "midpoint":
        return propagator(H(t0 + h / 2), h)
    H1, H2 = H(t0 + (0.5 - SQ3 / 6) * h), H(t0 + (0.5 + SQ3 / 6) * h)
    if rule == "Magnus 4":
        return propagator((H1 + H2) / 2 + 1j * SQ3 * h / 12 * comm(H1, H2), h)
    if rule == "CF4":                                       # the factor with more of H1 acts first
        return propagator(CF_A * H1 + CF_B * H2, h) @ propagator(CF_B * H1 + CF_A * H2, h)
    raise ValueError(rule)


def integrate(H, T, r, rule, t0=0.0):
    """U(t0 + T, t0) with r steps of the rule."""
    U = np.eye(H(t0).shape[0], dtype=complex)
    h = T / r
    for k in range(r):
        U = step(H, t0 + k * h, h, rule) @ U
    return U


def dyson_terms(H, t, K, steps=4000):
    """D_0, ..., D_K of the Dyson series of U(t, 0) for a Hamiltonian H(t),
    from dD_n/dt = -i H(t) D_{n-1} with the Runge-Kutta rule of fourth order."""
    d = H(0.0).shape[0]
    D = np.zeros((K + 1, d, d), dtype=complex)
    D[0] = np.eye(d)
    h = t / steps

    def rhs(Ht, D):
        out = np.zeros_like(D)
        out[1:] = -1j * Ht @ D[:-1]
        return out

    for k in range(steps):
        Ha, Hm, Hb = H(k * h), H((k + 0.5) * h), H((k + 1) * h)
        k1 = rhs(Ha, D)
        k2 = rhs(Hm, D + h / 2 * k1)
        k3 = rhs(Hm, D + h / 2 * k2)
        k4 = rhs(Hb, D + h * k3)
        D = D + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return D


# ------------------------------------------------------------ the driven qubit
class DrivenQubit:
    """H(t) = delta/2 Z + g/2 (cos(omega t) X + sin(omega t) Y), Eq. (4.drivenqubit)."""

    def __init__(self, delta=1.0, g=0.8, omega=2.5):
        self.delta, self.g, self.omega = delta, g, omega
        self.ops = [delta / 2 * Z, g / 2 * X, g / 2 * Y]
        self.funcs = [lambda t: np.ones_like(t), lambda t: np.cos(omega * t), lambda t: np.sin(omega * t)]

    def H(self, t):
        return sum(f(t) * O for f, O in zip(self.funcs, self.ops))

    def rotating_frame(self):
        """The constant Hamiltonian of the frame that rotates with the drive."""
        return (self.delta - self.omega) / 2 * Z + self.g / 2 * X

    def exact(self, t):
        """U(t, 0) = exp(-i omega t Z/2) exp(-i t H_rot), Eq. (4.drivenqubitexact)."""
        return propagator(self.omega / 2 * Z, t) @ propagator(self.rotating_frame(), t)

    def series(self, t):
        """Omega_1, Omega_2, Omega_3 over [0, t]."""
        return magnus_series(self.ops, self.funcs, t)


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)

    # ------------------------------------------------------------ two pulses
    print("=== Two pulses of area theta: X then Z, and Z then X")
    for theta in (np.pi / 4, 0.1):
        xz = propagator(Z, theta) @ propagator(X, theta)              # X acts first
        zx = propagator(X, theta) @ propagator(Z, theta)
        O1 = -1j * theta * (X + Z)
        O2 = 0.5 * comm(-1j * theta * Z, -1j * theta * X)             # later with earlier, Eq. (4.magnustrotter)
        e1 = norm(exp_antihermitian(O1) - xz)
        e2 = norm(exp_antihermitian(O1 + O2) - xz)
        e2wrong = norm(exp_antihermitian(O1 - O2) - xz)
        print(f"    theta = {theta:.4f}: || U_XZ - U_ZX || = {norm(xz - zx):.4f}; error of exp(Omega_1) {e1:.2e}, "
              f"of exp(Omega_1 + Omega_2) {e2:.2e}, with the sign of the other order {e2wrong:.2e}")
        assert e2 < e1 < e2wrong

    # ------------------------------------------------- commuting Hamiltonians
    f = lambda t: 1 + 0.5 * np.sin(3 * t)
    H0 = 0.3 * Z + 0.4 * X
    Hc = lambda t: f(t) * H0
    T = 2.0
    area = T + 0.5 * (1 - np.cos(3 * T)) / 3
    err = norm(propagator(H0, area) - integrate(Hc, T, 2000, "CF4"))
    print(f"\n=== H(t) = f(t) H_0: exp(Omega_1) = exp(-i H_0 int f) differs from the propagator by {err:.1e}")
    assert err < 1e-11

    # ------------------------------------------------------- the linear test
    print("\n=== H(t) = Z + t X: Omega_2 = T^3 [Z, X]/12 = i T^3 Y/6, Eq. (4.magnuslinear)")
    for T in (0.5, 1.0):
        O = magnus_series([Z, X], [lambda t: np.ones_like(t), lambda t: t], T)
        d = norm(O[1] - T ** 3 * comm(Z, X) / 12)
        exact = integrate(lambda t: Z + t * X, T, 2000, "CF4")
        print(f"    T = {T}: || Omega_2 - T^3 [Z, X]/12 || = {d:.1e}; error of the propagator with K = 1, 2, 3 terms: "
              + ", ".join(f"{norm(exp_antihermitian(sum(O[:K])) - exact):.2e}" for K in (1, 2, 3)))
        assert d < 1e-13

    # --------------------------------------------------------- the driven qubit
    q = DrivenQubit()
    print(f"\n=== Driven qubit: delta = {q.delta}, g = {q.g}, omega = {q.omega}")
    T = 4.0
    numerical = integrate(q.H, T, 4000, "CF4")
    print(f"    closed formula against the commutator-free rule with 4000 steps at T = {T}: {norm(numerical - q.exact(T)):.1e}")
    assert norm(numerical - q.exact(T)) < 1e-11
    wR = np.sqrt((q.delta - q.omega) ** 2 + q.g ** 2)
    print(f"    generalized Rabi frequency {wR:.6f}; largest probability of a flip g^2/Omega_R^2 = {q.g ** 2 / wR ** 2:.4f}; "
          f"|| H(t) || = {norm(q.H(0.3)):.6f} at all times, so that the integral of the norm reaches pi at t = "
          f"{np.pi / norm(q.H(0.3)):.4f}")

    # the series as the logarithm of the Dyson series
    t = 0.8
    D = dyson_terms(q.H, t, 3)
    O = q.series(t)
    logs = [D[1], D[2] - D[1] @ D[1] / 2, D[3] - (D[1] @ D[2] + D[2] @ D[1]) / 2 + D[1] @ D[1] @ D[1] / 3]
    print(f"    Magnus terms from the Dyson terms at t = {t}, Eq. (4.magnusdyson): differences "
          + ", ".join(f"{norm(a - b):.1e}" for a, b in zip(logs, O)))
    assert all(norm(a - b) < 1e-9 for a, b in zip(logs, O))
    print("    Dyson series truncated at order K against the Magnus series with K terms: error, and defect of unitarity of the Dyson sum")
    for K in (1, 2, 3):
        S = sum(D[:K + 1])
        print(f"        K = {K}: Dyson {norm(S - q.exact(t)):.2e} (|| S^+ S - 1 || = {norm(S.conj().T @ S - np.eye(2)):.2e}), "
              f"Magnus {norm(exp_antihermitian(sum(O[:K])) - q.exact(t)):.2e}")

    print("\n=== The series on one interval [0, t] (Table 4.magnusqubit)")
    print(f"{'t':>6s} {'int ||H||':>10s} {'K = 1':>10s} {'K = 2':>10s} {'K = 3':>10s} {'flip, exact':>12s} {'flip, K = 1':>12s}")
    series = {}
    for t in (0.25, 0.5, 1.0, 2.0, 4.0, 6.0):
        O = q.series(t)
        errs = [norm(exp_antihermitian(sum(O[:K])) - q.exact(t)) for K in (1, 2, 3)]
        flip = abs(q.exact(t)[1, 0]) ** 2
        flip1 = abs(exp_antihermitian(O[0])[1, 0]) ** 2
        series[t] = errs
        print(f"{t:6.2f} {norm(q.H(0.0)) * t:10.4f} " + " ".join(f"{e:10.2e}" for e in errs) + f" {flip:12.6f} {flip1:12.6f}")
    U1 = exp_antihermitian(q.series(4.0)[0])
    print(f"    exp(Omega_1) at t = 4 is unitary to {norm(U1.conj().T @ U1 - np.eye(2)):.1e} and wrong by {series[4.0][0]:.2f}")

    # the rotating frame: an interaction picture with H_0 = omega Z/2
    print("\n=== The rotating frame")
    for t in (1.0, 4.0):
        W = propagator(q.omega / 2 * Z, t)
        HI = W.conj().T @ (q.H(t) - q.omega / 2 * Z) @ W
        print(f"    t = {t}: || exp(i omega t Z/2) [H(t) - omega Z/2] exp(-i omega t Z/2) - H_rot || = {norm(HI - q.rotating_frame()):.1e}")
        assert norm(HI - q.rotating_frame()) < 1e-13
    print("    the Hamiltonian of the frame is constant: its first Magnus term is exact, and one exponential and one R_z give U(t, 0)")

    print("\n=== Integrators with exact exponentials against the closed formula, T = 4")
    rules = ("midpoint", "Magnus 4", "CF4")
    rs = (8, 16, 32, 64, 128)
    table = {}
    print(f"{'rule':>10s} " + " ".join(f"{'r = %d' % r:>9s}" for r in rs) + "   order")
    for rule in rules:
        errs = [norm(integrate(q.H, T, r, rule) - q.exact(T)) for r in rs]
        table[rule] = errs
        slope = np.log2(errs[-2] / errs[-1])
        print(f"{rule:>10s} " + " ".join(f"{e:9.2e}" for e in errs) + f"   {slope:5.2f}")
        assert abs(slope - (2 if rule == "midpoint" else 4)) < 0.1

    # ------------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))
    ts = np.linspace(0, 8, 401)
    ax[0].plot(ts, [abs(q.exact(t)[1, 0]) ** 2 for t in ts], "k-", lw=1.2, label="exact")
    tt = np.linspace(0.02, 8, 100)
    all_series = [q.series(t) for t in tt]
    ax[0].plot(tt, [abs(exp_antihermitian(O[0])[1, 0]) ** 2 for O in all_series], "C0--", lw=1, label="$K=1$")
    ax[0].plot(tt, [abs(exp_antihermitian(O[0] + O[1])[1, 0]) ** 2 for O in all_series], "C1-.", lw=1, label="$K=2$")
    ax[0].set_xlabel("$t$"); ax[0].set_ylabel("probability of a flip")
    ax[0].set_title("driven qubit", fontsize=10); ax[0].legend(fontsize=8)
    curves = np.array([[norm(exp_antihermitian(sum(O[:K])) - q.exact(t)) for K in (1, 2, 3)] for t, O in zip(tt, all_series)])
    for K, style in zip((1, 2, 3), ("C0-", "C1--", "C2-.")):
        ax[1].semilogy(tt, curves[:, K - 1], style, label=f"$K={K}$")
    ax[1].axvline(np.pi / norm(q.H(0.0)), color="k", ls=":", lw=1)
    ax[1].set_xlabel("length $t$ of the interval"); ax[1].set_ylabel("error of the propagator")
    ax[1].set_title("$K$ terms of the series", fontsize=10); ax[1].legend(fontsize=8)
    for rule, style in zip(rules, ("C0o-", "C1s-", "C2^-")):
        ax[2].loglog(rs, table[rule], style, ms=4, lw=1, label=rule)
    ax[2].loglog(rs, [table["midpoint"][0] * (rs[0] / r) ** 2 for r in rs], "k:", lw=0.8)
    ax[2].loglog(rs, [table["CF4"][0] * (rs[0] / r) ** 4 for r in rs], "k:", lw=0.8)
    ax[2].set_xlabel("steps $r$"); ax[2].set_title("integrators, $T=4$", fontsize=10); ax[2].legend(fontsize=8)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "magnusqubit"))
