"""Chapter 4, Secs. 4.2-4.4: product formulas for exp(-iHt) and their errors.

The class ``ProductFormula`` approximates the propagator of H = sum_j H_j by
the Lie-Trotter product (order 1, Eq. 4.first), the Strang product (order 2,
Eq. 4.second) or Suzuki's recursive products of order 4, 6, ... (Eq.
4.suzuki).  One step is stored as a chronological list of (term, coefficient)
pairs, so that the number of exponentials can be counted and a circuit
compiled from the same object.

Run as a script it treats the transverse-field Ising chain
H = -J sum_i Z_i Z_{i+1} - h sum_i X_i, split into its ZZ part and its X part:

* the spectral-norm error of the orders 1, 2, 4 and 6 against the number of
  steps, with the fitted slopes and the commutator bounds of Eqs. (4.bound1)
  and (4.bound2) (Table 4.errors, Fig. 4.formulas);
* the number of steps and of exponentials that each order needs for a given
  accuracy (Table 4.cost);
* the effective Hamiltonian of one step, H_eff = i log S(dt)/dt, its distance
  from H and from the leading Baker-Campbell-Hausdorff correction, and the
  shift of its eigenvalues (Table 4.heff).  For a two-term splitting the
  first- and second-order steps are unitarily equivalent and have identical
  eigenvalues, which the program asserts.

About ten seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from bookplot import savefig, plt


# ------------------------------------------------------------ model Hamiltonians
def site_operator(op, i, n):
    """The single-qubit operator `op` on qubit i of n (qubit 0 leftmost)."""
    ops = [G.I] * n
    ops[i] = op
    return G.kron(*ops)


def bond_operator(op, i, j, n):
    """op_i op_j on n qubits."""
    ops = [G.I] * n
    ops[i] = op
    ops[j] = op
    return G.kron(*ops)


def ising_terms(n, J=1.0, h=1.0, periodic=False):
    """The transverse-field Ising chain as two internally commuting pieces,
    H_ZZ = -J sum_i Z_i Z_{i+1} and H_X = -h sum_i X_i (Eq. 4.tfim)."""
    bonds = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    HZZ = sum(-J * bond_operator(G.Z, i, j, n) for i, j in bonds)
    HX = sum(-h * site_operator(G.X, i, n) for i in range(n))
    return [HZZ, HX]


def heisenberg_bond(i, j, n, J=1.0):
    """(J/4)(X_i X_j + Y_i Y_j + Z_i Z_j), one bond of Eq. (3.heisenbergpauli)."""
    return 0.25 * J * sum(bond_operator(P, i, j, n) for P in (G.X, G.Y, G.Z))


def heisenberg_terms(n, J=1.0, split="evenodd", periodic=False):
    """The Heisenberg chain split into even and odd bonds (two pieces, each a
    sum of commuting bond operators) or by Pauli type (XX, YY and ZZ pieces)."""
    bonds = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if periodic and n > 2 else [])
    if split == "evenodd":
        even = sum(heisenberg_bond(i, j, n, J) for i, j in bonds if i % 2 == 0)
        odd = sum(heisenberg_bond(i, j, n, J) for i, j in bonds if i % 2 == 1)
        return [even, odd]
    if split == "pauli":
        return [0.25 * J * sum(bond_operator(P, i, j, n) for i, j in bonds) for P in (G.X, G.Y, G.Z)]
    raise ValueError("split must be 'evenodd' or 'pauli'")


# ---------------------------------------------------------------- the formulas
def suzuki_coefficient(order):
    """p_k = 1/(4 - 4^(1/(2k-1))) for the step from order 2k-2 to order 2k."""
    k = order // 2
    return 1.0 / (4.0 - 4.0 ** (1.0 / (2 * k - 1)))


def formula_sequence(m, order):
    """One step of unit length as a chronological list of (term, coefficient):
    the first entry is the exponential that acts first on the state."""
    if order == 1:
        return [(j, 1.0) for j in range(m)]
    if order == 2:
        seq = [(j, 0.5) for j in range(m - 1)] + [(m - 1, 1.0)] + [(j, 0.5) for j in reversed(range(m - 1))]
        return seq
    if order < 2 or order % 2:
        raise ValueError("order must be 1 or an even number")
    p = suzuki_coefficient(order)
    lower = formula_sequence(m, order - 2)
    seq = []
    for scale in (p, p, 1 - 4 * p, p, p):
        seq += [(j, c * scale) for j, c in lower]
    return merge(seq)


def merge(seq):
    """Combine neighboring exponentials of the same term into one."""
    out = []
    for j, c in seq:
        if out and out[-1][0] == j:
            out[-1] = (j, out[-1][1] + c)
        else:
            out.append((j, c))
    return out


class ProductFormula:
    """exp(-iHt) ~ S_p(t/r)^r for H = sum_j terms[j], with p = `order`."""

    def __init__(self, terms, order=2):
        self.terms = [np.asarray(T, dtype=complex) for T in terms]
        for T in self.terms:
            if not np.allclose(T, T.conj().T):
                raise ValueError("every term must be Hermitian")
        self.order = order
        self.sequence = formula_sequence(len(self.terms), order)
        # spectral decompositions, so that any exponential costs one product
        self._eig = [np.linalg.eigh(T) for T in self.terms]

    @property
    def hamiltonian(self):
        return sum(self.terms)

    def exponential(self, j, tau):
        """exp(-i tau H_j)."""
        w, V = self._eig[j]
        return (V * np.exp(-1j * tau * w)) @ V.conj().T

    def step(self, dt):
        """S_p(dt) as a matrix; the first entry of the sequence acts first."""
        U = np.eye(self.terms[0].shape[0], dtype=complex)
        for j, c in self.sequence:
            U = self.exponential(j, c * dt) @ U
        return U

    def evolve(self, t, r):
        """S_p(t/r)^r."""
        return np.linalg.matrix_power(self.step(t / r), r)

    def exponentials(self, r=1):
        """Number of exponentials in r consecutive steps, after merging the
        last factor of one step with the first factor of the next."""
        return len(merge(self.sequence * r))

    def error(self, t, r, exact=None):
        """Spectral norm of exp(-iHt) - S_p(t/r)^r."""
        exact = propagator(self.hamiltonian, t) if exact is None else exact
        return np.linalg.norm(exact - self.evolve(t, r), 2)

    def steps_for(self, t, eps, exact=None, r_max=1 << 20):
        """Smallest r with error <= eps, by doubling and bisection."""
        exact = propagator(self.hamiltonian, t) if exact is None else exact
        hi = 1
        while self.error(t, hi, exact) > eps:
            hi *= 2
            if hi > r_max:
                raise RuntimeError("accuracy not reached")
        lo = hi // 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.error(t, mid, exact) > eps:
                lo = mid
            else:
                hi = mid
        return hi


def propagator(H, t):
    """exp(-iHt) by diagonalization."""
    w, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * w)) @ V.conj().T


def comm(A, B):
    return A @ B - B @ A


def norm(A):
    return np.linalg.norm(A, 2)


def bound_first(terms, t, r):
    """Commutator bound of the first-order formula, Eq. (4.bound1):
    (t^2/2r) sum_j || [sum_{k>j} H_k, H_j] ||."""
    alpha = sum(norm(comm(sum(terms[j + 1:]), terms[j])) for j in range(len(terms) - 1))
    return t ** 2 / (2 * r) * alpha


def bound_second(terms, t, r):
    """Commutator bound of the second-order formula, Eq. (4.bound2)."""
    a = b = 0.0
    for j in range(len(terms) - 1):
        rest = sum(terms[j + 1:])
        a += norm(comm(rest, comm(rest, terms[j])))
        b += norm(comm(terms[j], comm(terms[j], rest)))
    return t ** 3 / r ** 2 * (a / 12 + b / 24)


# ------------------------------------------------------- effective Hamiltonian
def effective_hamiltonian(U, dt):
    """H_eff with U = exp(-i H_eff dt) and all eigenvalues of H_eff dt in (-pi, pi].

    U is normal; its eigenvectors are those of the Hermitian matrices
    (U + U^dagger)/2 and (U - U^dagger)/2i, and a generic real combination of
    the two is diagonalized with eigh so that the eigenvectors are orthonormal."""
    C = (U + U.conj().T) / 2
    S = (U - U.conj().T) / 2j
    for gamma in (0.37, 1.11, 2.03):
        _, V = np.linalg.eigh(np.cos(gamma) * C + np.sin(gamma) * S)
        D = V.conj().T @ U @ V
        if np.linalg.norm(D - np.diag(np.diag(D))) < 1e-9:
            phases = np.angle(np.diag(D))
            return (V * (-phases / dt)) @ V.conj().T
    raise RuntimeError("could not diagonalize the step")


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    n, J, h, t = 6, 1.0, 1.0, 1.0
    terms = ising_terms(n, J, h)
    H = sum(terms)
    exact = propagator(H, t)
    print(f"=== Transverse-field Ising chain, n = {n}, J = {J}, h = {h}: ||H|| = {norm(H):.6f}, "
          f"||[H_ZZ, H_X]|| = {norm(comm(*terms)):.6f}")

    # ------------------------------------------------ sequences and counts
    print("\n=== One step of each formula (two terms A = H_ZZ, B = H_X)")
    for p in (1, 2, 4, 6):
        pf = ProductFormula(terms, p)
        note = "" if p <= 2 else f"   p_k = {suzuki_coefficient(p):.10f}, 1 - 4 p_k = {1 - 4 * suzuki_coefficient(p):.10f}"
        print(f"order {p}: {pf.exponentials():3d} exponentials in one step, {pf.exponentials(10):4d} in ten steps{note}")
        assert abs(sum(c for j, c in pf.sequence if j == 0) - 1) < 1e-12 and abs(sum(c for j, c in pf.sequence if j == 1) - 1) < 1e-12
    seq4 = ProductFormula(terms, 4).sequence
    print("order 4, coefficients of A and B in chronological order:")
    print("   " + "  ".join(f"{'AB'[j]}:{c:+.6f}" for j, c in seq4))

    # ------------------------------------------------------ error against r
    print(f"\n=== Spectral-norm error of S_p(t/r)^r at t = {t} (Table 4.errors)")
    rs = [1, 2, 4, 8, 16, 32, 64]
    errs = {p: [ProductFormula(terms, p).error(t, r, exact) for r in rs] for p in (1, 2, 4, 6)}
    b1 = [bound_first(terms, t, r) for r in rs]
    b2 = [bound_second(terms, t, r) for r in rs]
    print(f"{'r':>4s} {'order 1':>11s} {'bound':>11s} {'order 2':>11s} {'bound':>11s} {'order 4':>11s} {'order 6':>11s}")
    for k, r in enumerate(rs):
        print(f"{r:4d} {errs[1][k]:11.3e} {b1[k]:11.3e} {errs[2][k]:11.3e} {b2[k]:11.3e} {errs[4][k]:11.3e} {errs[6][k]:11.3e}")
        assert errs[1][k] <= b1[k] * (1 + 1e-9) and errs[2][k] <= b2[k] * (1 + 1e-9)
    slopes = {}
    for p in (1, 2, 4, 6):
        ok = [k for k, e in enumerate(errs[p]) if e > 1e-11 and rs[k] >= 4]
        slopes[p] = np.polyfit(np.log([rs[k] for k in ok]), np.log([errs[p][k] for k in ok]), 1)[0]
    print("fitted slopes for r >= 4: " + ", ".join(f"order {p}: {slopes[p]:.2f}" for p in slopes))
    print(f"bound / error at r = 64: first order {b1[-1] / errs[1][-1]:.2f}, second order {b2[-1] / errs[2][-1]:.2f}")

    # --------------------------------------------- cost at a given accuracy
    print("\n=== Steps r and exponentials needed for an error eps (Table 4.cost)")
    cost = {}
    for T in (1.0, 5.0):
        ex = propagator(H, T)
        print(f"t = {T}")
        print(f"{'eps':>8s} " + " ".join(f"{'r(' + str(p) + ')':>7s} {'exp':>7s}" for p in (1, 2, 4, 6)))
        for eps in (1e-2, 1e-4, 1e-6):
            row = []
            for p in (1, 2, 4, 6):
                pf = ProductFormula(terms, p)
                if p == 1 and eps < 1e-5:
                    # the first-order count follows from the 1/r law; the bisection would take too long
                    r1 = pf.steps_for(T, 1e-4, ex)
                    r = int(np.ceil(r1 * 1e-4 / eps))
                else:
                    r = pf.steps_for(T, eps, ex)
                row.append((r, pf.exponentials(1) + (r - 1) * (pf.exponentials(2) - pf.exponentials(1))))
                cost[(T, eps, p)] = row[-1]
            print(f"{eps:8.0e} " + " ".join(f"{r:7d} {e:7d}" for r, e in row))

    # ------------------------------------------------ effective Hamiltonian
    print("\n=== Effective Hamiltonian of one step, H_eff = i log S(dt)/dt (Table 4.heff)")
    A, B = terms
    E = np.linalg.eigvalsh(H)
    print(f"{'order':>5s} {'dt':>6s} {'||H_eff - H||':>14s} {'||H_eff - H - corr||':>21s} {'max |E_eff - E|':>16s} {'E0_eff - E0':>13s}")
    heff_rows = []
    for p in (1, 2):
        pf = ProductFormula(terms, p)
        for dt in (0.2, 0.1, 0.05, 0.025):
            Heff = effective_hamiltonian(pf.step(dt), dt)
            if p == 1:      # S_1 = e^{-iB dt} e^{-iA dt}:  H_eff = H + (i dt/2)[A, B] + O(dt^2)
                corr = 0.5j * dt * comm(A, B)
            else:           # S_2 = e^{-iA dt/2} e^{-iB dt} e^{-iA dt/2}:  H_eff = H + (dt^2/24)[A + 2B, [A, B]] + O(dt^4)
                corr = dt ** 2 / 24 * comm(A + 2 * B, comm(A, B))
            Eeff = np.linalg.eigvalsh(Heff)
            row = (p, dt, norm(Heff - H), norm(Heff - H - corr), np.abs(Eeff - E).max(), Eeff[0] - E[0])
            heff_rows.append(row)
            print(f"{p:5d} {dt:6.3f} {row[2]:14.3e} {row[3]:21.3e} {row[4]:16.3e} {row[5]:13.3e}")
    # the two steps are unitarily equivalent for a two-term splitting
    dt = 0.1
    S1, S2 = ProductFormula(terms, 1).step(dt), ProductFormula(terms, 2).step(dt)
    W = ProductFormula(terms, 1).exponential(0, dt / 2)          # e^{-iA dt/2}
    assert np.allclose(W @ S1 @ W.conj().T, S2)
    p1 = np.sort(np.angle(np.linalg.eigvals(S1))); p2 = np.sort(np.angle(np.linalg.eigvals(S2)))
    print(f"two-term splitting: S_2 = W S_1 W^dagger with W = exp(-iA dt/2); largest difference of eigenphases {np.abs(p1 - p2).max():.1e}")

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    rr = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    marks = {1: "o", 2: "s", 4: "^", 6: "D"}
    for p in (1, 2, 4, 6):
        pf = ProductFormula(terms, p)
        e = np.array([pf.error(t, int(r), exact) for r in rr])
        keep = e > 3e-13
        ax[0].loglog(rr[keep], e[keep], marks[p] + "-", ms=4, label=f"order {p}")
        ne = np.array([pf.exponentials(1) + (int(r) - 1) * (pf.exponentials(2) - pf.exponentials(1)) for r in rr])
        ax[1].loglog(ne[keep], e[keep], marks[p] + "-", ms=4, label=f"order {p}")
    ax[0].loglog(rr, [bound_first(terms, t, r) for r in rr], "k:", lw=1, label="bounds, orders 1 and 2")
    ax[0].loglog(rr, [bound_second(terms, t, r) for r in rr], "k:", lw=1)
    ax[0].set_xlabel("number of steps $r$"); ax[0].set_ylabel(r"$\Vert e^{-iHt}-S_p(t/r)^r\Vert$")
    ax[1].set_xlabel("number of exponentials"); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    ax[0].set_title(f"Ising chain, $n={n}$, $t={t:g}$", fontsize=10); ax[1].set_title("the same errors against the cost", fontsize=10)
    for a in ax: a.set_ylim(1e-13, 20)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "formulas"))
