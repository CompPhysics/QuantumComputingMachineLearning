"""Chapter 4, Sec. 4.11: the Magnus expansion for time-dependent Hamiltonians.

The propagator of a time-dependent Hamiltonian is written as one exponential,
U(t) = exp(Omega(t)), and Omega as the Magnus series Omega_1 + Omega_2 + ...
(Eqs. 4.magnus1-4.magnus3).  The program treats two Hamiltonians of the form
H(t) = K_0 + f(t) K_1 on four qubits:

* the pairing model (one qubit per level, two pairs) along the smooth ramp of
  Sec. 4.9, H(t) = H_0 + sin^2(pi t/2T) V with T = 5;
* the Lipkin model (one qubit per doublet, N = 4) with an interaction that is
  driven at resonance, V(t) = V_0 cos(omega t), omega = 2 eps, for four periods.

It prints

* the error of the propagator exp(Omega_1 + ... + Omega_K), K = 1, 2, 3, for
  one interval of growing length, with the integral of the norm that enters
  the convergence criterion (Table 4.magnusseries);
* the error of three integrators with exact exponentials: the midpoint rule,
  the fourth-order Magnus step with one commutator (Eq. 4.magnus4) and the
  commutator-free step of fourth order (Eq. 4.cf4) (Table 4.magnusorder);
* the Pauli strings of the commutator i[K_0, K_1], and the check that on every
  bond they are a rotation about z of the interaction on that bond, so that
  the Magnus step needs no gates beyond those of the midpoint step;
* the same integrators as circuits, each exponential replaced by a product
  formula of order two or four, with the number of CNOT gates (Table
  4.magnuscircuit, Fig. 4.magnus);
* the Trotter step as a Magnus expansion: the convergence criterion for the
  Ising chain of Table 4.heff.

About ten seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from numpy.polynomial import Chebyshev
import gates as G
from models import LipkinModel
from mapped_models import lipkin_level_encoding
from pauli import PauliSum
from product_formulas import ProductFormula, propagator, comm, norm, site_operator, ising_terms
from adiabatic import pairing_pieces, sector, smooth
from bookplot import savefig, plt

SQ3 = np.sqrt(3.0)
CF_A, CF_B = (3 - 2 * SQ3) / 12, (3 + 2 * SQ3) / 12      # Eq. (4.cf4)
MATCHINGS = [[(0, 1), (2, 3)], [(0, 2), (1, 3)], [(0, 3), (1, 2)]]


# ------------------------------------------------------------------ the models
def bond_split(M, n=4):
    """Split a Hermitian matrix on four qubits into its diagonal part and the
    three perfect matchings of the bonds that carry its two-qubit strings."""
    D = np.diag(np.diag(M))
    strings = PauliSum.from_matrix(M - D, n).terms
    out = [D]
    for matching in MATCHINGS:
        piece = np.zeros_like(D, dtype=complex)
        for label, c in strings.items():
            if tuple(i for i, ch in enumerate(label) if ch != "I") in matching:
                piece = piece + c * PauliSum({label: 1.0}, n).matrix()
        out.append(piece)
    assert np.allclose(sum(out), M)
    return out


class DrivenModel:
    """H(t) = K0 + f(t) K1 on four qubits for 0 <= t <= T.

    C = i[K0, K1] is the only commutator that the fourth-order Magnus step
    needs.  K0, K1 and C are stored split into a diagonal part and three
    matchings of bonds, the pieces of the product formulas."""

    def __init__(self, name, K0, K1, f, T):
        self.name, self.K0, self.K1, self.f, self.T = name, K0, K1, f, T
        self.C = 1j * comm(K0, K1)
        self.parts = [bond_split(M) for M in (K0, K1, self.C)]

    def H(self, t):
        return self.K0 + self.f(t) * self.K1

    def combination(self, b, c):
        """K0 + b K1 + c C."""
        return self.K0 + b * self.K1 + c * self.C

    def pieces(self, b, c):
        """The same operator as [diagonal, matching 1, matching 2, matching 3]."""
        return [p0 + b * p1 + c * pc for p0, p1, pc in zip(*self.parts)]

    def half_spread(self, t):
        """|| H(t) - c ||, minimized over the constant c."""
        w = np.linalg.eigvalsh(self.H(t))
        return (w[-1] - w[0]) / 2


def pairing_ramp(T=5.0):
    H0, pieces = pairing_pieces(4, 1.0)
    return DrivenModel("pairing ramp", H0, sum(pieces), lambda t: smooth(t / T), T)


def driven_lipkin(chi0=1.5, eps=1.0, periods=4):
    N = 4
    V0 = -chi0 * eps / (N - 1)
    K0 = lipkin_level_encoding(LipkinModel(N, eps=eps, V=0.0)).matrix()
    K1 = lipkin_level_encoding(LipkinModel(N, eps=0.0, V=V0)).matrix()
    omega = 2 * eps
    return DrivenModel("driven Lipkin", K0, K1, lambda t: np.cos(omega * t), periods * 2 * np.pi / omega)


# ------------------------------------------------------- the Magnus series
def magnus_series(ops, funcs, t, degree=40):
    """Omega_1, Omega_2, Omega_3 over [0, t] for H(t') = sum_a funcs[a](t') ops[a],
    Eqs. (4.magnus1)-(4.magnus3).  The nested integrals of the scalar
    functions are done exactly for their Chebyshev interpolants."""
    f = [Chebyshev.interpolate(fa, degree, domain=[0, t]) for fa in funcs]
    F = [fa.integ(lbnd=0) for fa in f]                                  # int_0^t1 f_a
    m = len(ops)
    O1 = sum(-1j * F[a](t) * ops[a] for a in range(m))
    O2 = np.zeros_like(O1)
    O3 = np.zeros_like(O1)
    for a in range(m):
        for b in range(m):
            Fab = (f[a] * F[b]).integ(lbnd=0)                           # int f_a(t1) int f_b(t2)
            if a != b:
                O2 = O2 - 0.5 * Fab(t) * comm(ops[a], ops[b])
            for c in range(m):
                Iabc = (f[a] * (f[b] * F[c]).integ(lbnd=0)).integ(lbnd=0)(t)
                O3 = O3 + 1j / 6 * Iabc * (comm(ops[a], comm(ops[b], ops[c])) + comm(ops[c], comm(ops[b], ops[a])))
    return O1, O2, O3


def exp_antihermitian(Omega):
    """exp(Omega) for Omega = -iK with K Hermitian."""
    return propagator(1j * Omega, 1.0)


# ------------------------------------------------------------ the integrators
# One step of length h starting at t0 is a chronological list of triples
# (b, c, fraction): the factor exp(-i fraction h (K0 + b K1 + c C)); the first
# entry acts first.
def midpoint(model, t0, h):
    """Second order, Eq. (4.midpoint)."""
    return [(model.f(t0 + h / 2), 0.0, 1.0)]


def gauss_values(model, t0, h):
    return model.f(t0 + (0.5 - SQ3 / 6) * h), model.f(t0 + (0.5 + SQ3 / 6) * h)


def magnus4(model, t0, h):
    """Fourth order with one commutator, Eq. (4.magnus4): for H = K0 + f K1,
    [H(t1), H(t2)] = (f2 - f1)[K0, K1]."""
    f1, f2 = gauss_values(model, t0, h)
    return [((f1 + f2) / 2, SQ3 * h / 12 * (f2 - f1), 1.0)]


def cf4(model, t0, h):
    """Fourth order without commutators, Eq. (4.cf4): two half steps."""
    f1, f2 = gauss_values(model, t0, h)
    return [(2 * (CF_B * f1 + CF_A * f2), 0.0, 0.5), (2 * (CF_A * f1 + CF_B * f2), 0.0, 0.5)]


RULES = {"midpoint": midpoint, "Magnus 4": magnus4, "CF4": cf4}


def evolve(model, rule, r, order=None):
    """U(T, 0) with r steps of `rule`.  With order = None every exponential is
    exact; otherwise it is one step of the product formula of that order for
    the pieces [diagonal, matching 1, matching 2, matching 3]."""
    U = np.eye(model.K0.shape[0], dtype=complex)
    h = model.T / r
    for k in range(r):
        for b, c, fraction in rule(model, k * h, h):
            if order is None:
                U = propagator(model.combination(b, c), fraction * h) @ U
            else:
                U = ProductFormula(model.pieces(b, c), order).step(fraction * h) @ U
    return U


def cnots_per_step(rule_name, order):
    """A second-order formula for [diagonal, M1, M2, M3] applies five matchings
    of two bonds, three CNOT gates per bond; the fourth-order formula is five
    of these; CF4 has two exponentials per step."""
    return (2 if rule_name == "CF4" else 1) * (1 if order == 2 else 5) * 5 * 2 * 3


def z_rotation(q, phi, n=4):
    """R_z(phi) = exp(-i phi Z/2) on qubit q."""
    return propagator(site_operator(G.Z, q, n), phi / 2)


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    models = [pairing_ramp(5.0), driven_lipkin()]
    refs = {}
    for mdl in models:
        refs[mdl.name] = evolve(mdl, cf4, 8192)
        check = norm(refs[mdl.name] - evolve(mdl, magnus4, 4096))
        spreads = [mdl.half_spread(t) for t in np.linspace(0, mdl.T, 401)]
        print(f"=== {mdl.name}: T = {mdl.T:.6f}, ||K0|| = {norm(mdl.K0):.4f}, ||K1|| = {norm(mdl.K1):.4f}, "
              f"||[K0, K1]|| = {norm(mdl.C):.4f}")
        print(f"    half spread of the spectrum of H(t): between {min(spreads):.4f} and {max(spreads):.4f}; "
              f"reference propagator: CF4 with 8192 steps, differs from Magnus 4 with 4096 steps by less than 1e-10")
        assert check < 1e-10
    pair, lip = models
    psi0 = np.zeros(16, dtype=complex); psi0[0] = 1.0
    psiT = refs[lip.name] @ psi0
    Jz = lip.K0                                                         # eps = 1: K0 = J_z
    print(f"driven Lipkin model from |0000>: probability of |0000> after four periods {abs(psiT[0]) ** 2:.6f}, "
          f"<J_z> = {np.vdot(psiT, Jz @ psiT).real:.6f} (initially {np.vdot(psi0, Jz @ psi0).real:.1f})")

    # ---------------------------------------------- the series on one interval
    print("\n=== Driven Lipkin model: the Magnus series on one interval [0, t] (Table 4.magnusseries)")
    series = {}
    ones = lambda x: np.ones_like(x)
    print(f"{'t':>6s} {'int ||H-c||':>12s} {'K = 1':>10s} {'K = 2':>10s} {'K = 3':>10s}")
    full = DrivenModel(lip.name, lip.K0, lip.K1, lip.f, lip.T)
    for t in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        grid = np.linspace(0, t, 201)
        y = np.array([lip.half_spread(x) for x in grid])
        integral = float(np.sum((y[1:] + y[:-1]) / 2) * (grid[1] - grid[0]))
        full.T = t
        exact = evolve(full, cf4, 2048)
        O = magnus_series([lip.K0, lip.K1], [ones, lip.f], t)
        assert all(np.allclose(Ok, -Ok.conj().T) for Ok in O)               # every term is anti-Hermitian
        errs = [norm(exp_antihermitian(sum(O[:K])) - exact) for K in (1, 2, 3)]
        series[t] = (integral, errs)
        print(f"{t:6.3f} {integral:12.4f} " + " ".join(f"{e:10.2e}" for e in errs))

    # ------------------------------------------ integrators, exact exponentials
    print("\n=== Integrators with exact exponentials: || U_r - U(T, 0) || (Table 4.magnusorder)")
    steps = {pair.name: (10, 20, 40, 80, 160), lip.name: (16, 32, 64, 128, 256)}
    exact_err = {}
    for mdl in models:
        print(f"{mdl.name}: steps " + " ".join(f"{r:9d}" for r in steps[mdl.name]) + "   order")
        for name, rule in RULES.items():
            errs = [norm(evolve(mdl, rule, r) - refs[mdl.name]) for r in steps[mdl.name]]
            exact_err[(mdl.name, name)] = errs
            slope = np.log2(errs[-2] / errs[-1])
            print(f"{name:>10s}       " + " ".join(f"{e:9.2e}" for e in errs) + f"   {slope:5.2f}")
            assert abs(slope - (2 if name == "midpoint" else 4)) < 0.15
    # the convergence criterion as a step size, and what happens beyond it
    hmax = np.pi / max(pair.half_spread(t) for t in np.linspace(0, pair.T, 101))
    long_ramp = pairing_ramp(20.0)
    ref20 = evolve(long_ramp, cf4, 8192)
    idx = sector(4, 2)
    gaps = [np.linalg.eigvalsh(long_ramp.combination(s, 0.0)[np.ix_(idx, idx)]) for s in (0.0, 1.0)]
    d = [w[4] - w[0] for w in gaps]
    print(f"pairing ramp: dt (E_max - E_min)/2 < pi for dt < {hmax:.4f}.  In the two-pair sector E_4 - E_0 goes from {d[0]:.4f} to "
          f"{d[1]:.4f} along the ramp, and dt (E_4 - E_0) = 2 pi for dt between {2 * np.pi / d[1]:.4f} and {2 * np.pi / d[0]:.4f}.")
    print("Ramp with T = 20, error against the step:")
    for r in (17, 19, 20, 23, 40, 80):
        e = [norm(evolve(long_ramp, rule, r) - ref20) for rule in RULES.values()]
        print(f"    r = {r:3d}, dt = {20 / r:.4f}: midpoint {e[0]:.2e}, Magnus 4 {e[1]:.2e}, CF4 {e[2]:.2e}")
    # for a linear f the CF4 step is two half steps with H taken at t_mid -+ h/3
    lin = DrivenModel("linear", pair.K0, pair.K1, lambda t: 0.3 + 0.1 * t, 1.0)
    (b1, _, _), (b2, _, _) = cf4(lin, 0.2, 0.4)
    assert abs(b1 - lin.f(0.4 - 0.4 / 3)) < 1e-14 and abs(b2 - lin.f(0.4 + 0.4 / 3)) < 1e-14
    print("for a Hamiltonian that is linear in t the two exponentials of CF4 hold H(t_mid - h/3) and H(t_mid + h/3): checked")

    # -------------------------------------------------- the commutator on a bond
    print("\n=== The commutator C = i[K0, K1] and its bonds")
    rng = np.random.default_rng(5)
    for mdl in models:
        P = PauliSum.from_matrix(mdl.C, 4)
        labels = sorted(P.terms)
        print(f"{mdl.name}: {len(labels)} strings of weight two, for example " + ", ".join(f"{P.terms[l].real:+.4f} {l}" for l in labels[:4]))
        kappas = {}
        for m, matching in enumerate(MATCHINGS):
            base, cpiece = mdl.parts[1][m + 1], mdl.parts[2][m + 1]
            # every bond (p, q) of the matching: C_bond = kappa R_z^(q)(pi/2) K1_bond R_z^(q)(-pi/2)
            for p, q in matching:
                sel = lambda M: sum(c * PauliSum({l: 1.0}, 4).matrix() for l, c in PauliSum.from_matrix(M, 4).terms.items()
                                    if tuple(i for i, ch in enumerate(l) if ch != "I") == (p, q))
                B0, B1 = sel(base), sel(cpiece)
                R = z_rotation(q, np.pi / 2)
                quarter = R @ B0 @ R.conj().T
                kappa = np.vdot(quarter, B1).real / np.vdot(quarter, quarter).real
                assert np.allclose(B1, kappa * quarter)
                kappas[(p, q)] = kappa
                b, c = rng.normal(size=2)
                rho, phi = np.hypot(b, c * kappa), np.arctan2(c * kappa, b)
                Rphi = z_rotation(q, phi)
                assert np.allclose(b * B0 + c * B1, rho * Rphi @ B0 @ Rphi.conj().T)
        print("    b K1 + c C on the bond (p, q) = rho R_z^(q)(phi) K1_bond R_z^(q)(-phi), rho e^{i phi} = b + i c kappa, kappa = "
              + ", ".join(f"({p},{q}): {k:+.4f}" for (p, q), k in kappas.items()))
    h = pair.T / 20
    b, c, _ = magnus4(pair, 2.0, h)[0]
    print(f"pairing ramp, step of dt = {h} at t = 2: s = {b:.6f}, c = {c:.6e}; phase of the pair transfer between levels 0 and 3: "
          f"{np.arctan2(6 * c, b):.6f} rad, modulus {np.hypot(b, 6 * c) / b:.8f} times s")

    # ---------------------------------------------------------- as circuits
    print("\n=== The integrators as circuits (Table 4.magnuscircuit): error || V - U(T, 0) || and CNOT gates")
    circuit = {}
    for mdl in models:
        print(f"{mdl.name}")
        print(f"{'time':>10s} {'formula':>8s} " + " ".join(f"{'r = %d' % r:>19s}" for r in steps[mdl.name][:4]))
        for order in (2, 4):
            for name, rule in RULES.items():
                rows = []
                for r in steps[mdl.name][:4]:
                    V = evolve(mdl, rule, r, order)
                    assert norm(V.conj().T @ V - np.eye(16)) < 1e-10
                    rows.append((norm(V - refs[mdl.name]), r * cnots_per_step(name, order)))
                circuit[(mdl.name, name, order)] = rows
                print(f"{name:>10s} {'S_%d' % order:>8s} " + " ".join(f"{e:9.2e} ({n:6d})" for e, n in rows))
    # the splitting of the Magnus step conserves what the midpoint step conserves
    number = sum(site_operator((G.I - G.Z) / 2, q, 4) for q in range(4))
    V = evolve(pair, magnus4, 10, 2)
    assert norm(comm(V, number)) < 1e-12
    print("pairing ramp, Magnus 4 with S_2: the circuit commutes with the number of pairs (to 1e-12)")
    parity = G.kron(G.Z, G.Z, G.Z, G.Z)
    V = evolve(lip, magnus4, 16, 2)
    assert norm(comm(V, parity)) < 1e-12
    print("driven Lipkin, Magnus 4 with S_2: the circuit commutes with the parity Z Z Z Z (to 1e-12)")

    # ------------------------------------------- a Trotter step as a Magnus series
    A, B = ising_terms(6, 1.0, 1.0)
    print(f"\n=== The Trotter step of the Ising chain (n = 6, J = h = 1) as a piecewise constant Hamiltonian: "
          f"||H_ZZ|| + ||H_X|| = {norm(A) + norm(B):.4f}, the series for H_eff converges for dt < {np.pi / (norm(A) + norm(B)):.4f}")
    for dt in (0.2, 0.1, 0.05):
        X, Y = -1j * B * dt, -1j * A * dt                               # A acts first
        O = [X + Y, 0.5 * comm(X, Y), (comm(X, comm(X, Y)) + comm(Y, comm(Y, X))) / 12]
        S1 = propagator(B, dt) @ propagator(A, dt)
        print(f"    dt = {dt:5.3f}: || exp(Omega_1 + ... + Omega_K) - S_1 || = "
              + ", ".join(f"{norm(exp_antihermitian(sum(O[:K])) - S1):.2e}" for K in (1, 2, 3)))

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.3))
    ts = np.linspace(0.1, 3.2, 32)
    full = DrivenModel(lip.name, lip.K0, lip.K1, lip.f, lip.T)
    curves = []
    integrals = []
    for t in ts:
        full.T = t
        exact = evolve(full, cf4, 1024)
        O = magnus_series([lip.K0, lip.K1], [ones, lip.f], t)
        curves.append([norm(exp_antihermitian(sum(O[:K])) - exact) for K in (1, 2, 3)])
        grid = np.linspace(0, t, 201)
        y = np.array([lip.half_spread(x) for x in grid])
        integrals.append(float(np.sum((y[1:] + y[:-1]) / 2) * (grid[1] - grid[0])))
    curves = np.array(curves)
    for K, style in zip((1, 2, 3), ("C0-", "C1--", "C2-.")):
        ax[0].semilogy(ts, curves[:, K - 1], style, label=f"$K={K}$")
    t_pi = float(np.interp(np.pi, integrals, ts))
    ax[0].axvline(t_pi, color="k", ls=":", lw=1)
    ax[0].set_xlabel("length $t$ of the interval"); ax[0].set_ylabel("error of the propagator")
    ax[0].set_title("driven Lipkin: $K$ terms of the series", fontsize=10); ax[0].legend(fontsize=8)
    print(f"\ndriven Lipkin model: the integral of ||H - c|| reaches pi at t = {t_pi:.4f}")
    styles = {("midpoint", 2): "C0o-", ("Magnus 4", 2): "C1s-", ("CF4", 2): "C2^-",
              ("midpoint", 4): "C0o--", ("Magnus 4", 4): "C1s--", ("CF4", 4): "C2^--"}
    for a, mdl in zip(ax[1:], models):
        for (name, order), style in styles.items():
            rows = circuit[(mdl.name, name, order)]
            a.loglog([n for _, n in rows], [e for e, _ in rows], style, ms=4, lw=1, label=f"{name}, $S_{order}$")
        a.set_xlabel("CNOT gates"); a.set_title(mdl.name + ": circuits", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "magnus"))
