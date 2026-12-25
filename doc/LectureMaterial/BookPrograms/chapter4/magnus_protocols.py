"""Chapter 4, Sec. 4.11.6: two driven protocols as circuits, and what they cost.

The pairing model (one qubit per level, two pairs) and the Lipkin model (one
qubit per doublet, N = 4) are driven for a time T = 2 with a coupling that
rises and falls smoothly,

    pairing:  g(t)   = 0.50 + 0.40 sin^2(pi t/T),
    Lipkin:   chi(t) = 0.50 + 0.70 sin^2(pi t/T),

and, as a control, quenched to a constant coupling (g = 1, chi = 1.5).  The
program prints

* the control: for a constant Hamiltonian every Magnus integrator is exact and
  the whole error of a circuit is the error of the product formula;
* the whole interval as one exponential: Omega_2 vanishes because the drive is
  symmetric about T/2, and Omega_1 alone is wrong by 0.25;
* the error in time of the midpoint rule, the Magnus step and the
  commutator-free step with exact exponentials (Table 4.magnustemporal), in the
  Schroedinger and in the interaction picture;
* the circuits.  Every exponent is written as a sum of Pauli strings,
  Eq. (4.paulisum), and each string is one rotation with the gadget of
  Eq. (3.gadget), 2(w - 1) CNOT gates for a string of weight w; the strings
  are applied as a second-order formula, Eq. (4.paulisplit), or as its
  fourth-order composition.  For every combination the program checks the
  error budget of Eq. (4.budget), the leakage out of the symmetry sector, and
  finds the smallest number of intervals on the grid 4, 8, ..., 512 with an
  error below 1e-4 (Table 4.magnuscost);
* the same with the bond gates of Sec. 4.7 in place of single strings, and in
  the interaction picture (Table 4.magnusbond);
* Fig. 4.magnusprotocols.

The circuits built from single Pauli strings follow the conventions of the
project "Magnus expansions for quantum dynamics" (strings in lexicographic
order I, X, Y, Z, read from the last qubit to the first; no merging of
rotations), and the numbers of that project are asserted below.

About thirty seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from models import LipkinModel
from mapped_models import lipkin_level_encoding
from pauli import PauliSum, string_matrix
from product_formulas import ProductFormula, propagator, norm, site_operator, suzuki_coefficient
from adiabatic import pairing_pieces, sector
from magnus import DrivenModel, magnus_series, exp_antihermitian, midpoint, magnus4, cf4, evolve, cnots_per_step, bond_split
from magnus_qubit import integrate
from bookplot import savefig, plt

T_FINAL = 2.0
GRID = (4, 8, 16, 32, 64, 128, 256, 512)
TARGET = 1e-4
RULES = {"midpoint": midpoint, "Magnus 4": magnus4, "CF4": cf4}


# ------------------------------------------------------------------ the models
def drive(base, amp, T=T_FINAL):
    return lambda t: base + amp * np.sin(np.pi * t / T) ** 2


def pairing_protocol(base=0.5, amp=0.4, T=T_FINAL):
    """H(t) = H_0 + g(t) V for the pairing model with four levels."""
    H0, pieces = pairing_pieces(4, 1.0)
    return DrivenModel("pairing", H0, sum(pieces), drive(base, amp, T), T)


def lipkin_protocol(base=0.5, amp=0.7, T=T_FINAL, N=4):
    """H(t) = J_z - chi(t)/(2(N-1)) (J_+^2 + J_-^2) for the Lipkin model."""
    K0 = lipkin_level_encoding(LipkinModel(N, eps=1.0, V=0.0)).matrix()
    K1 = lipkin_level_encoding(LipkinModel(N, eps=0.0, V=-1.0 / (N - 1))).matrix()
    return DrivenModel("Lipkin", K0, K1, drive(base, amp, T), T)


def sector_projector(name):
    """The states that the exact evolution can reach: two pairs for the pairing
    model; for the Lipkin model the three symmetric states with an even number
    of particles in the upper level."""
    if name == "pairing":
        idx = sector(4, 2)
        B = np.eye(16)[:, idx]
    else:
        B = np.zeros((16, 3))
        for j, weight in enumerate((0, 2, 4)):
            idx = sector(4, weight)
            B[idx, j] = 1 / np.sqrt(len(idx))
    return B @ B.T


def initial_state(name):
    """|1100> (the two lowest levels filled) and |0000> (all particles below)."""
    psi = np.zeros(16, dtype=complex)
    psi[int("1100", 2) if name == "pairing" else 0] = 1.0
    return psi


def observable(name):
    """Occupation of the highest level; fraction of particles in the upper level."""
    n = [site_operator((G.I - G.Z) / 2, p, 4) for p in range(4)]
    return n[3] if name == "pairing" else sum(n) / 4


# ------------------------------------------- exponents as sums of Pauli strings
class PauliCompiler:
    """Circuits for exp(-i tau (K0 + b K1 + c C)) from single Pauli rotations.

    The strings are ordered lexicographically (I, X, Y, Z) with the last qubit
    as the leading letter.  One second-order step applies half of every
    rotation in this order and then in the opposite order, Eq. (4.paulisplit);
    the fourth-order step is five of these, Eq. (4.suzuki).  The coefficient
    of the identity is a global phase and is restored exactly."""

    def __init__(self, model):
        sums = [PauliSum.from_matrix(M, 4).terms for M in (model.K0, model.K1, model.C)]
        labels = sorted({l for s in sums for l in s if set(l) != {"I"}}, key=lambda l: l[::-1])
        self.labels = labels
        self.coeff = np.array([[s.get(l, 0.0).real for l in labels] for s in sums])     # 3 x strings
        self.identity = np.array([s.get("IIII", 0.0).real for s in sums])
        self.matrices = [string_matrix(l) for l in labels]
        self.weights = np.array([sum(ch != "I" for ch in l) for l in labels])

    def step(self, U, b, c, tau, order):
        """Multiply U from the left by the circuit; returns (U, rotations, CNOT gates)."""
        k = self.coeff[0] + b * self.coeff[1] + c * self.coeff[2]
        k0 = self.identity[0] + b * self.identity[1] + c * self.identity[2]
        ids = [i for i in range(len(k)) if abs(k[i] * tau) > 1e-14]
        p = suzuki_coefficient(4)
        scales = [1.0] if order == 2 else [p, p, 1 - 4 * p, p, p]
        for scale in scales:
            U = np.exp(-1j * scale * tau * k0) * U
            for i in ids + ids[::-1]:
                angle = scale * tau * k[i] / 2
                U = np.cos(angle) * U - 1j * np.sin(angle) * (self.matrices[i] @ U)
        return U, len(scales) * 2 * len(ids), len(scales) * 4 * int(sum(self.weights[ids] - 1))

    def evolve(self, model, rule, r, order):
        """U(T, 0) with r steps of the rule in time; (U, rotations, CNOT gates)."""
        U = np.eye(16, dtype=complex)
        rotations = cnots = 0
        h = model.T / r
        for n in range(r):
            for b, c, fraction in rule(model, n * h, h):
                U, nr, nc = self.step(U, b, c, fraction * h, order)
                rotations += nr
                cnots += nc
        return U, rotations, cnots


# ------------------------------------------------------- the interaction picture
class InteractionPicture:
    """H_I(t) = f(t) exp(i K0 t) K1 exp(-i K0 t) for a diagonal K0, Eq. (4.vinteraction)."""

    def __init__(self, model):
        assert np.allclose(model.K0, np.diag(np.diag(model.K0)))
        self.model = model
        d = np.diag(model.K0).real
        self.diff = d[:, None] - d[None, :]
        self.pieces = [P for P in bond_split(model.K1) if norm(P) > 1e-14]

    def rotate(self, M, t):
        return M * np.exp(1j * self.diff * t)

    def H(self, t):
        return self.model.f(t) * self.rotate(self.model.K1, t)

    def back(self, UI):
        """U(T, 0) = exp(-i K0 T) U_I(T, 0)."""
        return propagator(self.model.K0, self.model.T) @ UI

    def evolve(self, rule, r, order=None):
        """U(T, 0) from r steps for H_I: with exact exponentials, or with every
        exponential split into the matchings of the bonds (midpoint and CF4)."""
        m = self.model
        if order is None:
            return self.back(integrate(self.H, m.T, r, rule))
        U = np.eye(16, dtype=complex)
        h = m.T / r
        s3 = np.sqrt(3.0)
        a, b = (3 - 2 * s3) / 12, (3 + 2 * s3) / 12
        for n in range(r):
            t0 = n * h
            if rule == "midpoint":
                combos = [[(1.0, t0 + h / 2)]]
            else:
                t1, t2 = t0 + (0.5 - s3 / 6) * h, t0 + (0.5 + s3 / 6) * h
                combos = [[(b, t1), (a, t2)], [(a, t1), (b, t2)]]
            for combo in combos:
                terms = [sum(w * m.f(t) * self.rotate(P, t) for w, t in combo) for P in self.pieces]
                U = ProductFormula(terms, order).step(h) @ U
        return self.back(U)

    def cnots(self, rule, r, order):
        """Three matchings of two bonds: 5 exponentials of matchings per S_2 step."""
        return r * (2 if rule == "CF4" else 1) * (1 if order == 2 else 5) * 5 * 2 * 3


def first_below(rows, target=TARGET):
    """First entry (m, error, ...) of rows with error <= target."""
    for row in rows:
        if row[1] <= target:
            return row
    return None


# The numbers of the project "Magnus expansions for quantum dynamics" (run
# 20261210_article_01 and cost_table.tex): error with exact exponentials for
# m = 4 intervals, and (intervals, error, CNOT gates) at the common accuracy.
PROJECT_TEMPORAL = {"pairing": (2.405925e-02, 4.547756e-03, 1.981698e-03),
                    "Lipkin": (3.033378e-02, 2.116969e-03, 4.467317e-04)}
PROJECT_COST = {("pairing", "midpoint", 2): (512, 3.39e-05, 24576), ("pairing", "Magnus 4", 2): (512, 3.34e-05, 49152),
                ("pairing", "CF4", 2): (256, 3.34e-05, 24576), ("pairing", "CF4", 4): (16, 6.45e-06, 7680),
                ("Lipkin", "midpoint", 2): (64, 9.13e-05, 3072), ("Lipkin", "Magnus 4", 2): (64, 8.75e-05, 6144),
                ("Lipkin", "CF4", 2): (32, 8.75e-05, 3072), ("Lipkin", "CF4", 4): (8, 2.06e-05, 3840)}
PROJECT_LEAKAGE = {("pairing", "midpoint", 2): 1.1011e-14, ("Lipkin", "midpoint", 2): 2.4697e-10,
                   ("Lipkin", "CF4", 4): 7.8253e-15}


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    models = [pairing_protocol(), lipkin_protocol()]
    static = {"pairing": pairing_protocol(1.0, 0.0), "Lipkin": lipkin_protocol(1.5, 0.0)}
    refs, compilers, frames = {}, {}, {}

    # ------------------------------------- the Hamiltonians and their strings
    print("=== The two protocols, T = 2")
    for mdl in models:
        refs[mdl.name] = evolve(mdl, cf4, 4096)
        assert norm(refs[mdl.name] - evolve(mdl, cf4, 2048)) < 1e-11
        compilers[mdl.name] = pc = PauliCompiler(mdl)
        frames[mdl.name] = InteractionPicture(mdl)
        in_H = [l for l, k in zip(pc.labels, pc.coeff[0] + pc.coeff[1]) if abs(k) > 1e-14]
        in_C = [l for l, k in zip(pc.labels, pc.coeff[2]) if abs(k) > 1e-14]
        two = [l for l in in_H if sum(ch != "I" for ch in l) == 2]
        print(f"{mdl.name}: H(t) has {len(in_H)} strings, {len(two)} of weight two ({', '.join(two[:4])}, ...), "
              f"{4 * len(two)} CNOT gates per second-order step;")
        print(f"    the commutator i[K0, K1] adds {len(in_C)} of weight two ({', '.join(in_C[:4])}, ...); "
              f"coupling between {mdl.f(0.0):.2f} and {mdl.f(1.0):.2f}")
    # the matrices are those of the project, written there with qubit p as bit p
    raising = []
    for p in range(4):
        x = np.zeros((16, 16))
        for bits in range(16):
            if not (bits >> (3 - p)) & 1:                     # here qubit p is the letter p of the label
                x[bits | (1 << (3 - p)), bits] = 1
        raising.append(x)
    number = [x @ x.T for x in raising]
    Jp = sum(raising)
    assert np.allclose(models[0].K0, sum(2 * p * number[p] for p in range(4)))
    assert np.allclose(models[0].K1, -0.5 * sum(x @ y.T for x in raising for y in raising))
    assert np.allclose(models[1].K0, sum(number) - 2 * np.eye(16))
    assert np.allclose(models[1].K1, -(Jp @ Jp + (Jp @ Jp).T) / 6)
    print("pairing: K0 = sum_p 2p n_p, g K1 = -(g/2) sum_pq P+_p P_q;  Lipkin: K0 = J_z, chi K1 = -chi/6 (J_+^2 + J_-^2): checked")

    # ----------------------------------------------- control: constant coupling
    print("\n=== Control: a quench to a constant coupling (g = 1, chi = 1.5)")
    for name, mdl in static.items():
        exact = propagator(mdl.combination(mdl.f(0.0), 0.0), mdl.T)
        pc = PauliCompiler(mdl)
        worst = max(norm(evolve(mdl, rule, 4) - exact) for rule in RULES.values())
        e2 = [norm(pc.evolve(mdl, midpoint, m, 2)[0] - exact) for m in (16, 32, 64)]
        e4 = [norm(pc.evolve(mdl, midpoint, m, 4)[0] - exact) for m in (16, 32, 64)]
        same = norm(pc.evolve(mdl, cf4, 16, 2)[0] - pc.evolve(mdl, midpoint, 32, 2)[0])
        print(f"{name}: integrators with exact exponentials, four steps: error {worst:.1e}.  Strings with S_2, m = 16, 32, 64: "
              + ", ".join(f"{e:.2e}" for e in e2) + f" (order {np.log2(e2[1] / e2[2]):.2f}); with S_4: "
              + ", ".join(f"{e:.2e}" for e in e4) + f" (order {np.log2(e4[1] / e4[2]):.2f})")
        print(f"    commutator-free step with 16 intervals = midpoint with 32, as circuits: {same:.1e}")
        assert worst < 1e-12 and same < 1e-12

    # ------------------------------------- the whole interval as one exponential
    print("\n=== The whole interval [0, T] as one exponential")
    ones = lambda x: np.ones_like(x)
    for mdl in models:
        O = magnus_series([mdl.K0, mdl.K1], [ones, mdl.f], mdl.T)
        errs = [norm(exp_antihermitian(sum(O[:K])) - refs[mdl.name]) for K in (1, 2, 3)]
        grid = np.linspace(0, mdl.T, 401)
        y = np.array([mdl.half_spread(t) for t in grid])
        yI = np.array([mdl.f(t) * (np.linalg.eigvalsh(mdl.K1)[-1] - np.linalg.eigvalsh(mdl.K1)[0]) / 2 for t in grid])
        integral = lambda v: float(np.sum((v[1:] + v[:-1]) / 2) * (grid[1] - grid[0]))
        print(f"{mdl.name}: || Omega_2 || = {norm(O[1]):.1e} (the drive is symmetric about T/2); error with K = 1, 2, 3 terms: "
              + ", ".join(f"{e:.4f}" for e in errs))
        print(f"    integral of the half width of the spectrum: {integral(y):.3f} for H(t), {integral(yI):.3f} for H_I(t); pi = 3.142")
        assert norm(O[1]) < 1e-12
        # the same in the interaction picture, with the integrals by Gauss-Legendre quadrature
        fr = frames[mdl.name]
        x, w = np.polynomial.legendre.leggauss(40)
        t1s, w1s = (x + 1) * mdl.T / 2, w * mdl.T / 2
        O1 = sum(-1j * wi * fr.H(ti) for ti, wi in zip(t1s, w1s))
        O2 = np.zeros((16, 16), dtype=complex)
        for ti, wi in zip(t1s, w1s):
            inner = sum(wj * ti / 2 * fr.H((xj + 1) * ti / 2) for xj, wj in zip(x, w))      # int_0^t1 H_I
            O2 = O2 - 0.5 * wi * (fr.H(ti) @ inner - inner @ fr.H(ti))
        eI = [norm(fr.back(exp_antihermitian(Om)) - refs[mdl.name]) for Om in (O1, O1 + O2)]
        print(f"    interaction picture: error of exp(-i K0 T) exp(Omega_1) {eI[0]:.4f}, with Omega_2 {eI[1]:.4f} "
              f"(|| Omega_2 || = {norm(O2):.4f})")

    # ------------------------------------------------ the error in time alone
    print("\n=== Integrators with exact exponentials, || U_m - U(T, 0) || (Table 4.magnustemporal)")
    temporal, temporalI = {}, {}
    for mdl in models:
        fr = frames[mdl.name]
        assert norm(fr.evolve("CF4", 2048) - refs[mdl.name]) < 1e-10        # both pictures give the same propagator
        print(f"{mdl.name}: m = " + " ".join(f"{m:9d}" for m in GRID))
        for name, rule in RULES.items():
            temporal[(mdl.name, name)] = e = [norm(evolve(mdl, rule, m) - refs[mdl.name]) for m in GRID]
            print(f"{name:>10s}      " + " ".join(f"{x:9.2e}" for x in e))
        for name in RULES:
            temporalI[(mdl.name, name)] = e = [norm(fr.evolve(name, m) - refs[mdl.name]) for m in GRID]
            print(f"{name:>10s} (I)  " + " ".join(f"{x:9.2e}" for x in e))
        mine = tuple(temporal[(mdl.name, name)][0] for name in RULES)
        assert np.allclose(mine, PROJECT_TEMPORAL[mdl.name], rtol=1e-5), (mine, PROJECT_TEMPORAL[mdl.name])
    print("the errors at m = 4 agree with those of the project to five digits")

    # -------------------------------------------------- circuits of single strings
    print("\n=== Circuits from single Pauli rotations: total error, its two parts, CNOT gates, leakage")
    circuits = {}
    combos = [("midpoint", 2), ("Magnus 4", 2), ("CF4", 2), ("midpoint", 4), ("Magnus 4", 4), ("CF4", 4)]
    for mdl in models:
        pc, P, psi0 = compilers[mdl.name], sector_projector(mdl.name), initial_state(mdl.name)
        for name, order in combos:
            rows = []
            for i, m in enumerate(GRID):
                U, rot, cn = pc.evolve(mdl, RULES[name], m, order)
                assert norm(U.conj().T @ U - np.eye(16)) < 1e-11
                total = norm(U - refs[mdl.name])
                time_error = temporal[(mdl.name, name)][i]
                split_error = norm(U - evolve(mdl, RULES[name], m))
                assert total <= time_error + split_error + 1e-11          # Eq. (4.budget)
                psi = U @ psi0
                leak = float(np.linalg.norm(psi - P @ psi) ** 2)
                rows.append((m, total, split_error, time_error, rot, cn, leak))
            circuits[(mdl.name, name, order)] = rows
        print(f"{mdl.name}, m = 16:")
        for name, order in combos:
            m, total, split_error, time_error, rot, cn, leak = circuits[(mdl.name, name, order)][2]
            print(f"    {name:>9s} + S_{order}: total {total:.2e} = splitting {split_error:.2e} (+) time {time_error:.2e}; "
                  f"{rot:5d} rotations, {cn:5d} CNOT; leakage {leak:.1e}")

    print(f"\n=== Smallest m on the grid with || V - U(T, 0) || <= {TARGET:g} (Table 4.magnuscost)")
    print(f"{'model':>8s} {'time':>9s} {'formula':>7s} {'m':>4s} {'error':>10s} {'rotations':>10s} {'CNOT':>7s} {'leakage':>9s}")
    cost = {}
    for mdl in models:
        for name, order in combos:
            row = first_below(circuits[(mdl.name, name, order)])
            cost[(mdl.name, name, order)] = row
            if row is None:
                print(f"{mdl.name:>8s} {name:>9s} {'S_%d' % order:>7s}  not reached with 512 intervals "
                      f"({circuits[(mdl.name, name, order)][-1][1]:.2e})")
                continue
            m, total, _, _, rot, cn, leak = row
            print(f"{mdl.name:>8s} {name:>9s} {'S_%d' % order:>7s} {m:4d} {total:10.2e} {rot:10d} {cn:7d} {leak:9.1e}")
    for key, (m, err, cn) in PROJECT_COST.items():
        row = cost[key]
        assert row[0] == m and row[5] == cn and abs(row[1] / err - 1) < 5e-3, (key, row)
    for key, leak in PROJECT_LEAKAGE.items():
        assert abs(cost[key][6] / leak - 1) < 0.05, (key, cost[key][6])
    print("the rows midpoint + S_2, Magnus 4 + S_2, CF4 + S_2 and CF4 + S_4 agree with the table of the project "
          "(intervals, errors to three digits, CNOT gates, leakage)")

    # -------------------------------------------- bond gates and the interaction picture
    print(f"\n=== Bond gates instead of strings, and the interaction picture (Table 4.magnusbond): smallest m with error <= {TARGET:g}")
    print(f"{'model':>8s} {'picture':>12s} {'time':>9s} {'formula':>7s} {'m':>4s} {'error':>10s} {'CNOT':>7s}")
    bond = {}
    for mdl in models:
        fr = frames[mdl.name]
        for name, order in combos:
            rows = []
            for m in GRID:
                e = norm(evolve(mdl, RULES[name], m, order) - refs[mdl.name])
                rows.append((m, e, m * cnots_per_step(name, order)))
                if e <= TARGET:
                    break
            bond[(mdl.name, "Schroedinger", name, order)] = rows
        for name, order in (("midpoint", 2), ("CF4", 2), ("midpoint", 4), ("CF4", 4)):
            rows = []
            for m in GRID:
                e = norm(fr.evolve(name, m, order) - refs[mdl.name])
                rows.append((m, e, fr.cnots(name, m, order)))
                if e <= TARGET:
                    break
            bond[(mdl.name, "interaction", name, order)] = rows
        for (mname, picture, name, order), rows in bond.items():
            if mname != mdl.name:
                continue
            m, e, cn = rows[-1]
            flag = "" if e <= TARGET else "   (not reached)"
            print(f"{mname:>8s} {picture:>12s} {name:>9s} {'S_%d' % order:>7s} {m:4d} {e:10.2e} {cn:7d}{flag}")
    # the pieces of H_I are the bond terms of K1 with rotated phases, and conserve what K1 conserves
    for mdl in models:
        fr = frames[mdl.name]
        t = 0.7
        Wt = propagator(mdl.K0, t)
        assert np.allclose(fr.H(t), mdl.f(t) * Wt.conj().T @ mdl.K1 @ Wt)
        Rz = lambda q, phi: propagator(site_operator(G.Z, q, 4), phi / 2)
        d = np.diag(mdl.K0).real
        lam = [d[1 << (3 - q)] - d[0] for q in range(4)]                  # energy of a flip of qubit q
        W = np.eye(16, dtype=complex)
        for q in range(4):
            W = Rz(q, -lam[q] * t) @ W                                  # exp(-i K0 t) up to a phase
        assert np.allclose(fr.rotate(mdl.K1, t), W.conj().T @ mdl.K1 @ W)
        print(f"{mdl.name}: H_I(t)/f(t) is K1 conjugated by the rotations R_z(-lambda_q t) of the qubits, lambda = "
              + ", ".join(f"{x:.0f}" for x in lam) + ": checked")

    # ---------------------------------------------------------------- observables
    print("\n=== Observables at t = T from the circuits of Table 4.magnuscost")
    dynamics = {}
    for mdl in models:
        O, psi0 = observable(mdl.name), initial_state(mdl.name)
        exact = np.vdot(refs[mdl.name] @ psi0, O @ refs[mdl.name] @ psi0).real
        st = static[mdl.name]
        Ust = propagator(st.combination(st.f(0.0), 0.0), st.T)
        print(f"{mdl.name}: exact {exact:.8f} (constant coupling: {np.vdot(Ust @ psi0, O @ Ust @ psi0).real:.8f})")
        for name, order in (("midpoint", 2), ("CF4", 4)):
            for m in (4, 16):
                U = compilers[mdl.name].evolve(mdl, RULES[name], m, order)[0]
                value = np.vdot(U @ psi0, O @ U @ psi0).real
                print(f"    {name} + S_{order}, m = {m:3d}: {value:.8f} (error {value - exact:+.1e})")
        # curves for the figure: exact, static, and a coarse circuit sampled at its own steps
        ts = np.linspace(0, mdl.T, 81)
        curve, curve_static = [], []
        for t in ts:
            part = DrivenModel(mdl.name, mdl.K0, mdl.K1, mdl.f, max(t, 1e-9))
            psi = evolve(part, cf4, 64) @ psi0
            curve.append(np.vdot(psi, O @ psi).real)
            psi = propagator(st.combination(st.f(0.0), 0.0), t) @ psi0
            curve_static.append(np.vdot(psi, O @ psi).real)
        coarse = [(0.0, np.vdot(psi0, O @ psi0).real)]
        U = np.eye(16, dtype=complex)
        m = 8
        h = mdl.T / m
        for n in range(m):
            for b, c, fraction in midpoint(mdl, n * h, h):
                U = compilers[mdl.name].step(U, b, c, fraction * h, 2)[0]
            coarse.append(((n + 1) * h, np.vdot(U @ psi0, O @ U @ psi0).real))
        dynamics[mdl.name] = (ts, curve, curve_static, coarse)

    # ------------------------------------------------------------------- figure
    fig, ax = plt.subplots(2, 3, figsize=(9.6, 6.0))
    ylabels = {"pairing": r"$\langle n_3\rangle$", "Lipkin": "fraction in the upper level"}
    styles = {("midpoint", 2): "C0o-", ("Magnus 4", 2): "C1s-", ("CF4", 2): "C2^-", ("CF4", 4): "C2^--", ("Magnus 4", 4): "C1s--"}
    for row, mdl in enumerate(models):
        ts, curve, curve_static, coarse = dynamics[mdl.name]
        a = ax[row, 0]
        a.plot(ts, curve, "k-", lw=1.2, label="driven")
        a.plot(ts, curve_static, "C7--", lw=1, label="constant coupling")
        a.plot([t for t, _ in coarse], [v for _, v in coarse], "C0o", ms=3.5, label="midpoint, $S_2$, $m=8$")
        a.set_xlabel("$t$"); a.set_ylabel(ylabels[mdl.name]); a.set_title(mdl.name + ": observable", fontsize=10)
        a.legend(fontsize=7)
        a = ax[row, 1]
        for name, style in zip(RULES, ("C0o-", "C1s-", "C2^-")):
            a.loglog(GRID, temporal[(mdl.name, name)], style, ms=3.5, lw=1, label=name)
            a.loglog(GRID, temporalI[(mdl.name, name)], style[:2] + ":", ms=3.5, lw=1, mfc="none")
        a.set_ylim(1e-13, 1)
        a.set_xlabel("intervals $m$"); a.set_ylabel("error in time"); a.set_title(mdl.name + ": exact exponentials", fontsize=10)
        a.legend(fontsize=7)
        a = ax[row, 2]
        for (name, order), style in styles.items():
            rows = circuits[(mdl.name, name, order)]
            a.loglog([r[5] for r in rows], [r[1] for r in rows], style, ms=3.5, lw=1, label=f"{name}, $S_{order}$")
        a.axhline(TARGET, color="k", ls=":", lw=0.8)
        a.set_ylim(1e-12, 2)
        a.set_xlabel("CNOT gates"); a.set_ylabel("total error"); a.set_title(mdl.name + ": circuits of single strings", fontsize=10)
        a.legend(fontsize=7)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "magnusprotocols"))
