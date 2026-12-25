"""Chapter 7, Sec. 7.7: state preparation by nucleation.

The exact ground state of a small lattice (the seed) is prepared and the
lattice is grown in stages.  A stage adds sites in the state |+> and switches
on the bonds that touch them, Eq. (7.growth),

    H(s) = -J sum_bulk Z_i Z_j - s J sum_edges Z_i Z_j - h sum_i X_i ,

with the schedule s(u) = sin^2(pi u / 2), u = t/T, Eq. (7.growthschedule), and
first-order product-formula steps at the midpoints u_k = (k + 1/2)/N,
Eq. (7.growthtrotter).  The model is the transverse-field Ising model in the
convention of Eq. (4.tfim); on a bipartite lattice the sign of J is a matter
of flipping every second spin.

``IsingNucleation``   seed state, growth stages on any lattice (chain, grid),
                      first- and second-order product formulas on the state
                      vector, overlaps with the ground state of every stage,
                      gaps in the even-parity sector, CNOT counts
``chain_modes``       the free-fermion energies of the open chain, used for
                      the sector gap of long chains
``adiabatic_time_bound``, ``trotter_step_bound``
                      the sufficient conditions of Eqs. (7.growthtimeising)
                      and (7.growthstepsising)

As a script: the chain grown from two sites to twelve at J = 1, h = 1/2 (the
example of Sadia et al.), the overlap against the number of steps and the time
per stage (Fig. 7.nucleation), the gap along the stages and against the length
of the chain (Fig. 7.nucleationgap), the sufficient conditions against what
the simulation needs, and a 3 x 4 lattice grown from its two central columns.
About fifteen seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from bookplot import savefig, plt
from rodeo_checks import count


# ------------------------------------------------------------- small tools
def schedule(u):
    """s(u) = sin^2(pi u / 2): zero slope at both ends, Eq. (7.growthschedule)."""
    return np.sin(0.5 * np.pi * u) ** 2


def hadamard_all(psi, n):
    """H on every qubit: changes between the Z basis and the X basis."""
    t = np.asarray(psi).reshape((2,) * n)
    for q in range(n):
        a, b = t.take(0, axis=q), t.take(1, axis=q)
        t = np.stack([a + b, a - b], axis=q) / np.sqrt(2)
    return t.reshape(-1)


def even_states(n):
    """Indices of the X-basis states with an even number of ones (parity +1)."""
    idx = np.arange(2 ** n)
    par = np.zeros(2 ** n, dtype=int)
    for q in range(n):
        par ^= (idx >> q) & 1
    return idx[par == 0]


def even_sector_matrix(n, bonds, couplings, h):
    """-sum_b c_b Z_i Z_j - h sum_i X_i in the sector prod_i X_i = +1.

    In the X basis the field is diagonal and Z_i Z_j flips the bits i and j,
    which conserves the parity.  Qubit 0 is the leftmost (most significant) bit."""
    idx = even_states(n)
    pos = np.full(2 ** n, -1)
    pos[idx] = np.arange(len(idx))
    H = np.zeros((len(idx), len(idx)))
    ones = sum((idx >> q) & 1 for q in range(n))
    H[np.arange(len(idx)), np.arange(len(idx))] = -h * (n - 2 * ones)
    for (i, j), c in zip(bonds, couplings):
        if c != 0:
            mask = (1 << (n - 1 - i)) | (1 << (n - 1 - j))
            H[pos[idx ^ mask], np.arange(len(idx))] -= c
    return H, idx


def chain_modes(couplings, h):
    """Free-fermion energies of the open chain -sum_i J_i Z_i Z_{i+1} - h sum_i X_i.

    After the Jordan-Wigner transformation of Sec. 3.2 the chain is a quadratic
    form whose quasi-particle energies are the singular values of the bidiagonal
    matrix with 2h on the diagonal and -2 J_i above it.  The ground-state energy
    is minus half their sum, and the lowest excitation of the even-parity
    sector is the sum of the two smallest ones."""
    couplings = np.asarray(couplings, dtype=float)
    n = len(couplings) + 1
    M = 2 * h * np.eye(n) - 2 * np.diag(couplings, 1)
    return np.sort(np.linalg.svd(M, compute_uv=False))


def chain_sector_gap(couplings, h):
    lam = chain_modes(couplings, h)
    return float(lam[0] + lam[1])


def adiabatic_time_bound(eps, gap, J=1.0, n_edges=2):
    """Sufficient time per stage for an infidelity eps, Eq. (7.growthtimeising):
    T >= [n_e pi |J| / gap^2 + 7 n_e^2 pi^2 J^2 / (8 gap^3)] / sqrt(eps)."""
    return (n_edges * np.pi * abs(J) / gap ** 2 + 7 * n_edges ** 2 * np.pi ** 2 * J ** 2 / (8 * gap ** 3)) / np.sqrt(eps)


def trotter_step_bound(eta, T, n_bonds, J=1.0, h=0.5, n_edges=2):
    """Sufficient number of first-order steps per stage for an operator error eta,
    Eq. (7.growthstepsising): N >= [pi |J| n_e T / 8 + 2 |J h| n_b T^2] / eta."""
    return (np.pi * abs(J) * n_edges * T / 8 + 2 * abs(J * h) * n_bonds * T ** 2) / eta


# -------------------------------------------------------------- nucleation
class IsingNucleation:
    """Nucleation of the transverse-field Ising model on n sites.

    bonds   the bonds (i, j) of the final lattice
    stages  stages[0] is the list of seed sites; stages[k] the sites added in
            growth stage k.

    The register grows with the lattice: after stage k the state lives on the
    sites ``active(k)``, in increasing order of their labels (first site =
    leftmost qubit), so that the last stage has the register of the lattice."""

    def __init__(self, n, bonds, stages, J=1.0, h=0.5):
        self.n, self.J, self.h = count(n, "n", 2), float(J), float(h)
        self.bonds = [tuple(b) for b in bonds]
        self.stages = [list(s) for s in stages]
        if sorted(q for s in self.stages for q in s) != list(range(n)):
            raise ValueError("the stages must contain every site exactly once")
        self.n_stages = len(self.stages) - 1
        self._targets, self._diagonals = {}, {}

    # ---- the lattices used in the chapter
    @classmethod
    def chain(cls, n, seed=2, J=1.0, h=0.5):
        """Open chain; the seed sits in the middle and every stage adds one site at each end."""
        if (n - seed) % 2 or seed < 1 or seed > n:
            raise ValueError("n - seed must be even")
        lo = (n - seed) // 2
        stages = [list(range(lo, lo + seed))] + [[lo - k, lo + seed - 1 + k] for k in range(1, lo + 1)]
        return cls(n, [(i, i + 1) for i in range(n - 1)], stages, J, h)

    @classmethod
    def grid(cls, rows, columns, seed_columns=2, J=1.0, h=0.5):
        """rows x columns lattice with open boundaries, grown column by column from the
        central seed_columns columns, one column on each side per stage."""
        if (columns - seed_columns) % 2:
            raise ValueError("columns - seed_columns must be even")
        site = lambda r, c: c * rows + r
        bonds = [(site(r, c), site(r + 1, c)) for c in range(columns) for r in range(rows - 1)]
        bonds += [(site(r, c), site(r, c + 1)) for c in range(columns - 1) for r in range(rows)]
        lo = (columns - seed_columns) // 2
        col = lambda c: [site(r, c) for r in range(rows)]
        stages = [[q for c in range(lo, lo + seed_columns) for q in col(c)]]
        stages += [col(lo - k) + col(lo + seed_columns - 1 + k) for k in range(1, lo + 1)]
        return cls(rows * columns, bonds, stages, J, h)

    # ---- bookkeeping of a stage
    def active(self, k):
        """Sites present after stage k (k = 0: the seed), in increasing order."""
        return sorted(q for s in self.stages[:k + 1] for q in s)

    def bulk(self, k):
        """Bonds between sites that were present before stage k (for k = 0: the seed bonds)."""
        old = set(self.active(max(k - 1, 0)))
        return [b for b in self.bonds if b[0] in old and b[1] in old]

    def edges(self, k):
        """Bonds switched on in stage k: those that touch a site added in that stage."""
        if k == 0:
            return []
        now, new = set(self.active(k)), set(self.stages[k])
        return [b for b in self.bonds if b[0] in now and b[1] in now and (b[0] in new or b[1] in new)]

    def local_bonds(self, k, s=1.0):
        """Bonds and couplings of stage k at schedule value s, in the labels of its register."""
        loc = {q: a for a, q in enumerate(self.active(k))}
        pairs = [((loc[i], loc[j]), self.J) for i, j in self.bulk(k)]
        pairs += [((loc[i], loc[j]), s * self.J) for i, j in self.edges(k)]
        return [p for p, _ in pairs], [c for _, c in pairs]

    # ---- exact states (even-parity sector of the sites present)
    def ground_state(self, k, s=1.0, with_gap=False):
        """Ground state of the stage-k Hamiltonian at schedule value s on the register of
        that stage, and optionally the gap of the even-parity sector."""
        m = len(self.active(k))
        bonds, cs = self.local_bonds(k, s)
        H, idx = even_sector_matrix(m, bonds, cs, self.h)
        w, V = np.linalg.eigh(H)
        x = np.zeros(2 ** m)
        x[idx] = V[:, 0]
        psi = hadamard_all(x, m)
        return (psi, float(w[1] - w[0])) if with_gap else psi

    def seed_state(self):
        return self.ground_state(0)

    def extend(self, psi, k):
        """Add the sites of stage k in |+> to a state on the register of stage k - 1."""
        old, new = self.active(k - 1), sorted(self.stages[k])
        act = self.active(k)
        plus = np.ones(2 ** len(new)) / np.sqrt(2 ** len(new))
        t = np.kron(psi, plus).reshape((2,) * len(act))
        return np.moveaxis(t, range(len(act)), [act.index(q) for q in old + new]).reshape(-1)

    def product_start(self, k=0):
        """The exact ground state after stage k times |+> on all later sites: no evolution."""
        psi = self.ground_state(k)
        for j in range(k + 1, self.n_stages + 1):
            psi = self.extend(psi, j)
        return psi

    def target(self, k=None):
        k = self.n_stages if k is None else k
        if k not in self._targets:
            self._targets[k] = self.ground_state(k)
        return self._targets[k]

    def overlap(self, psi, k=None):
        return float(abs(np.vdot(self.target(k), psi)) ** 2)

    def sector_gap(self, k, s):
        """Gap of the even-parity sector of stage k at schedule value s (dense matrix)."""
        bonds, cs = self.local_bonds(k, s)
        w = np.linalg.eigvalsh(even_sector_matrix(len(self.active(k)), bonds, cs, self.h)[0])
        return float(w[1] - w[0])

    # ---- the circuit
    def _diagonal(self, k):
        """sum_bulk Z_i Z_j and sum_edges Z_i Z_j of stage k as diagonals of its register;
        the edge sum takes few distinct values, which are stored with their positions."""
        if k not in self._diagonals:
            m = len(self.active(k))
            idx = np.arange(2 ** m)
            z = [1 - 2 * ((idx >> (m - 1 - q)) & 1) for q in range(m)]
            bonds, _ = self.local_bonds(k)
            n_bulk = len(self.bulk(k))
            zb = sum((z[i] * z[j] for i, j in bonds[:n_bulk]), np.zeros(2 ** m))
            ze = sum((z[i] * z[j] for i, j in bonds[n_bulk:]), np.zeros(2 ** m))
            self._diagonals[k] = (zb,) + tuple(np.unique(ze, return_inverse=True))
        return self._diagonals[k]

    def _zz_layer(self, psi, k, s, dt, bulk_phase=None):
        """exp(+i dt J [sum_bulk ZZ + s sum_edges ZZ]): a diagonal phase."""
        zb, values, where = self._diagonal(k)
        if bulk_phase is None:
            bulk_phase = np.exp(1j * dt * self.J * zb)
        return bulk_phase * np.exp(1j * dt * self.J * s * values)[where] * psi

    def _x_layer(self, psi, dt):
        """exp(+i h dt X) on every qubit of the register, applied as two blocks of qubits."""
        m = int(np.log2(len(psi)))
        m1 = m // 2
        r = np.array([[np.cos(self.h * dt), 1j * np.sin(self.h * dt)],
                      [1j * np.sin(self.h * dt), np.cos(self.h * dt)]])
        block = lambda q: np.ones((1, 1)) if q == 0 else np.kron(r, block(q - 1))
        return (block(m1) @ psi.reshape(2 ** m1, 2 ** (m - m1)) @ block(m - m1).T).reshape(-1)

    def grow_stage(self, psi, k, T, N, order=1):
        """Growth stage k: the new sites are added and N product-formula steps of size T/N
        follow, with the schedule taken at the midpoints u = (step + 1/2)/N.  order = 1 is
        the circuit of Fig. 7.nucleationcircuit; order = 2 is the symmetric formula."""
        count(N, "N", 1)
        psi, dt = self.extend(psi, k).astype(complex), T / N
        m = len(self.active(k))
        m1 = m // 2
        r = lambda a: np.array([[np.cos(a), 1j * np.sin(a)], [1j * np.sin(a), np.cos(a)]])
        block = lambda q, a: np.ones((1, 1)) if q == 0 else np.kron(r(a), block(q - 1, a))
        left, right = block(m1, self.h * dt), block(m - m1, self.h * dt).T      # exp(+i h dt X) on all qubits
        bulk_phase = np.exp(1j * dt * self.J * self._diagonal(k)[0])
        if order == 2:
            psi = self._x_layer(psi, dt / 2)
        for step in range(N):
            psi = self._zz_layer(psi, k, schedule((step + 0.5) / N), dt, bulk_phase)
            if order == 1 or step < N - 1:
                psi = (left @ psi.reshape(2 ** m1, -1) @ right).reshape(-1)
            else:
                psi = self._x_layer(psi, dt / 2)
        return psi

    def grow(self, T, N, order=1, history=False):
        """All stages with time T and N steps each.  With history=True also the overlap
        with the exact ground state of the lattice reached after every stage."""
        psi, trace = self.seed_state(), []
        for k in range(1, self.n_stages + 1):
            psi = self.grow_stage(psi, k, T, N, order)
            if history:
                trace.append(self.overlap(psi, k))
        return (psi, trace) if history else psi

    def continuum(self, T, dt=0.05, history=False):
        """The adiabatic evolution itself: second-order steps small enough to be converged."""
        return self.grow(T, max(1, int(np.ceil(T / dt))), order=2, history=history)

    def cnots(self, N):
        """Two CNOT gates for every ZZ rotation (Sec. 4.6), one ZZ layer per step."""
        return 2 * N * sum(len(self.bulk(k)) + len(self.edges(k)) for k in range(1, self.n_stages + 1))


if __name__ == "__main__":
    J, h, n = 1.0, 0.5, 12
    nuc = IsingNucleation.chain(n, J=J, h=h)
    print(f"Ising chain grown from 2 to {n} sites, J = {J}, h = {h}")
    print("  stages:", nuc.stages)

    # ---- checks: the sector matrix, the free-fermion modes, the product formula
    from product_formulas import ising_terms
    small = IsingNucleation.chain(6, J=J, h=h)
    Hfull = sum(ising_terms(6, J, h))
    wfull, Vfull = np.linalg.eigh(Hfull)
    Hs, _ = even_sector_matrix(6, small.bonds, [J] * 5, h)
    ws = np.linalg.eigvalsh(Hs)
    assert abs(ws[0] - wfull[0]) < 1e-12 and abs(small.overlap(Vfull[:, 0]) - 1) < 1e-10
    assert small.active(2) == list(range(6)) and small.edges(2) == [(0, 1), (4, 5)]
    lam = chain_modes([J] * 5, h)
    assert abs(-0.5 * lam.sum() - ws[0]) < 1e-12 and abs(lam[0] + lam[1] - (ws[1] - ws[0])) < 1e-12
    cs = [0.3, 1, 1, 1, 0.3]
    wc = np.linalg.eigvalsh(even_sector_matrix(6, small.bonds, cs, h)[0])
    assert abs(chain_sector_gap(cs, h) - (wc[1] - wc[0])) < 1e-12
    assert abs(small.sector_gap(2, 0.3) - (wc[1] - wc[0])) < 1e-12
    print(f"  6 sites: E_0 = {ws[0]:.6f} from the even sector, the full matrix and the free-fermion modes;")
    print(f"           gap to the odd-parity partner {wfull[1] - wfull[0]:.2e}, gap of the even sector {ws[1] - ws[0]:.4f}")
    psi1, psi2 = small.grow(8.0, 4000, order=1), small.continuum(8.0)
    assert abs(np.vdot(psi1, psi2)) ** 2 > 1 - 1e-5
    odd = hadamard_all(psi1, 6)
    assert np.sum(np.abs(np.delete(odd, even_states(6))) ** 2) < 1e-20        # the parity is conserved

    # ---- the seed and the starting overlaps
    seed = nuc.product_start()
    plus = np.ones(2 ** n) / np.sqrt(2 ** n)
    w2 = np.linalg.eigvalsh(sum(ising_terms(2, J, h)))
    print(f"  seed: E_0(2 sites) = {w2[0]:.6f} = -sqrt(J^2 + 4 h^2);  overlaps with the {n}-site ground state: "
          f"|+>^{n} {nuc.overlap(plus):.4f}, seed x |+>^{n - 2} {nuc.overlap(seed):.4f}")
    assert abs(w2[0] + np.sqrt(J ** 2 + 4 * h ** 2)) < 1e-12
    # the seed as a circuit: H on the first qubit, R_y(theta) on the second, tan(theta) = 2h/J, one CNOT
    theta = np.arctan2(2 * h, J)
    circuit = np.array([np.cos(theta / 2), np.sin(theta / 2), np.sin(theta / 2), np.cos(theta / 2)]) / np.sqrt(2)
    assert abs(abs(circuit @ nuc.seed_state()) - 1) < 1e-12
    print(f"  seed circuit: Hadamard, R_y({theta:.4f}) and one CNOT gate")

    # ---- Fig. 7.nucleation, left: overlap against the number of steps per stage
    Ts = [5, 10, 15, 20, 25, 30, 35, 40]
    Ns = [10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    cmap = plt.get_cmap("viridis")
    print("\nOverlap with the 12-site ground state, first-order steps (rows: T per stage; columns: N per stage)")
    print("    T  " + "".join(f"{N:8d}" for N in Ns) + "   continuum")
    table = {}
    for T in Ts:
        row = [nuc.overlap(nuc.grow(T, N)) for N in Ns]
        table[T] = row + [nuc.overlap(nuc.continuum(T))]
        a.plot([0] + Ns, [nuc.overlap(seed)] + row, "o-", ms=3, lw=0.8, color=cmap((T - 5) / 35), label=f"$T={T}$")
        print(f"  {T:3d}  " + "".join(f"{p:8.4f}" for p in row) + f"   {table[T][-1]:.4f}")
    a.set_xlabel("product-formula steps per stage $N$"); a.set_ylabel("overlap with the ground state")
    a.legend(fontsize=7, ncol=2, loc="lower right")
    assert table[40][-2] > 0.99 and table[40][-1] > 0.9998 and table[5][-1] < 0.6
    print(f"  CNOT gates at N = 400 per stage: {nuc.cnots(400)} (two per ZZ rotation, {nuc.cnots(1)} per unit of N)")

    best = max((nuc.overlap(nuc.grow(T, 400)), T) for T in range(15, 26))
    print(f"  largest overlap at N = 400: {best[0]:.4f} at T = {best[1]}; adiabatic limit at T = 40: {table[40][-1]:.5f}")

    # right: missing overlap against the time per stage for a fixed step
    Tfine = np.array([5, 10, 15, 20, 25, 30, 40, 50, 60, 80])
    cont = np.array([nuc.overlap(nuc.continuum(T, dt=0.025)) for T in Tfine])
    first = np.array([nuc.overlap(nuc.grow(T, int(4 * T))) for T in Tfine])
    second = np.array([nuc.overlap(nuc.grow(T, int(4 * T), order=2)) for T in Tfine])
    b.semilogy(Tfine, 1 - cont, "o-", ms=4, label="adiabatic evolution")
    b.semilogy(Tfine, 1 - first, "s--", ms=4, label="first order, $\\Delta t=0.25$")
    b.semilogy(Tfine, 1 - second, "^:", ms=4, label="symmetric, $\\Delta t=0.25$")
    b.set_xlabel("time per stage $T$"); b.set_ylabel("$1-p$"); b.legend(fontsize=8)
    fig.tight_layout(); savefig(fig, 7, "nucleation")
    print("\nMissing overlap 1 - p against the time per stage, step 0.25 (N = 4T)")
    print("    T    adiabatic    first order   symmetric    CNOTs")
    for T, c0, c1, c2 in zip(Tfine, cont, first, second):
        print(f"  {T:3d}    {1 - c0:.2e}     {1 - c1:.2e}      {1 - c2:.2e}     {nuc.cnots(int(4 * T))}")
    assert np.all(second > first) and 1 - cont[-1] < 1e-5
    for dt in (1.0, 0.5, 0.25):
        p1, p2 = nuc.overlap(nuc.grow(20, int(20 / dt))), nuc.overlap(nuc.grow(20, int(20 / dt), order=2))
        print(f"  T = 20, step {dt}: N = {int(20 / dt):3d}, CNOTs {nuc.cnots(int(20 / dt)):5d}, 1 - p first order {1 - p1:.2e}, symmetric {1 - p2:.2e}")

    # ---- stage by stage at T = 20 and T = 40
    for T in (20, 40):
        _, trace = nuc.continuum(T, dt=0.025, history=True)
        print(f"  T = {T}: overlap with the ground state of 4, 6, ..., {n} sites after each stage: "
              + ", ".join(f"{p:.4f}" for p in trace))

    # ---- Fig. 7.nucleationgap: the gap along the stages and against the length of the chain
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    u = np.linspace(0, 1, 101)
    print("\nGap of the even sector along each growth stage (free-fermion modes)")
    gmin = np.inf
    for k in range(1, nuc.n_stages + 1):
        m = 2 * k + 2
        gaps = [chain_sector_gap([schedule(x)] + [J] * (m - 3) + [schedule(x)], h) for x in u]
        gmin = min(gmin, min(gaps))
        a.plot(u, gaps, label=f"${m - 2}\\to{m}$ sites")
        print(f"  {m - 2:2d} -> {m:2d} sites: gap at u = 0 {gaps[0]:.4f}, minimum {min(gaps):.4f}, at u = 1 {gaps[-1]:.4f}")
    assert abs(nuc.sector_gap(3, 0.4) - chain_sector_gap([0.4] + [J] * 5 + [0.4], h)) < 1e-10
    ramp = [chain_sector_gap([schedule(x) * J] * (n - 1), h) for x in u]
    a.plot(u, ramp, "k--", label=f"all bonds at once, {n} sites")
    a.set_xlabel("$u=t/T$"); a.set_ylabel("gap of the even sector"); a.legend(fontsize=7)
    print(f"  minimum over all stages {gmin:.4f};  ramp of all {n - 1} bonds at once: minimum {min(ramp):.4f}")
    sizes = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    fine = np.linspace(0, 1, 401)
    g_grow = [min(chain_sector_gap([x] + [J] * (m - 3) + [x], h) for x in fine) for m in sizes]
    g_ramp = [min(chain_sector_gap([x * J] * (m - 1), h) for x in fine) for m in sizes]
    b.loglog(sizes, g_grow, "o-", ms=4, label="last growth stage")
    b.loglog(sizes, g_ramp, "s--", ms=4, label="all bonds at once")
    b.loglog(sizes, [5.3 / m for m in sizes], "k:", lw=0.8, label="$5.3/n$")
    b.set_xlabel("sites $n$"); b.set_ylabel("minimum gap of the even sector"); b.legend(fontsize=8)
    fig.tight_layout(); savefig(fig, 7, "nucleationgap")
    print("\nMinimum gap of the even sector against the number of sites")
    print("     n    last growth stage    all bonds at once    n * gap (ramp)")
    for m, g1, g2 in zip(sizes, g_grow, g_ramp):
        print(f"  {m:4d}        {g1:.4f}              {g2:.4f}             {m * g2:.3f}")

    # ---- the sufficient conditions against the simulation
    eps = 1e-3
    print(f"\nSufficient conditions for an infidelity {eps} per stage, gap {gmin:.4f}")
    T_all = adiabatic_time_bound(eps, gmin, J)
    T_half = adiabatic_time_bound(eps / 4, gmin, J)
    print(f"  time per stage, Eq. (7.growthtimeising): T >= {T_all:.3e} (whole budget), {T_half:.3e} (amplitude sqrt(eps)/2)")
    N_stage = [trotter_step_bound(np.sqrt(eps) / 2, T_half, 2 * k + 1, J, h) for k in range(1, nuc.n_stages + 1)]
    print("  steps per stage, Eq. (7.growthstepsising), eta = sqrt(eps)/2: " + ", ".join(f"{x:.2e}" for x in N_stage))
    print(f"  sum over the stages {sum(N_stage):.2e};  with the last stage for all five {5 * N_stage[-1]:.2e}")
    print(f"  simulation: T = 40 and N = 400 per stage give 1 - p = {1 - table[40][-2]:.1e}")

    # ---- two dimensions: 3 x 4 sites from the two central columns
    for hh in (1.0, 2.5):
        grid = IsingNucleation.grid(3, 4, J=J, h=hh)
        plus = np.ones(2 ** 12) / np.sqrt(2 ** 12)
        gaps = [grid.sector_gap(1, schedule(x)) for x in np.linspace(0, 1, 9 if hh == 1.0 else 3)]
        print(f"\n3 x 4 lattice, h = {hh}: seed of {len(grid.stages[0])} sites, {len(grid.edges(1))} bonds switched on in one stage; "
              f"gap {min(gaps):.3f}")
        print(f"  overlaps: |+>^12 {grid.overlap(plus):.4f}, seed x |+>^6 {grid.overlap(grid.product_start()):.4f}, "
              + ", ".join(f"T = {T}: {grid.overlap(grid.continuum(T)):.4f}" for T in (2, 5, 10, 20)))
