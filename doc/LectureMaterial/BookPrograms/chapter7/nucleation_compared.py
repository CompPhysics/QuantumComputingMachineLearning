"""Chapter 7, Secs. 7.7.4, 7.7.5 and 7.7.7: nucleation against other ways of preparing the input.

* The twelve-site Ising chain of ``nucleation.py`` at equal total evolution
  time: all bonds switched on at once from |+>^n, growth in two, five and ten
  stages (Fig. 7.initialization, left).
* The same comparison against the length of the chain, up to 96 sites, with
  the free-fermion form of the circuit: the growth keeps its gap, the ramp of
  all bonds needs a time that grows as n^2 (Fig. 7.initialization, right).
* Filtering: the rodeo algorithm on the product state, on the ramped state
  and on the nucleated state, with the number of cycles for an infidelity of
  1e-4 and the evolution time per accepted state including the preparation
  and the restarts, Eq. (7.restartcost) (Table 7.initialization).
* The models of the earlier sections: the pairing model grown level by level
  and the Heisenberg ring grown by dimers, against resolution refinement and
  against switching on all couplings at once (Table 7.growthmodels).

``GaussianChain``   covariance matrix of the Majorana operators of the open
                    Ising chain under the layers of the growth circuit
``growth_evolve``   adiabatic evolution along H0 + s(u) (H1 - H0) by exact
                    midpoint slices, for the small sectors of the other models

About twenty-five seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from models import PairingModel, HeisenbergModel
from refinement import Prolongation, pairing_refinement
from other_models import heisenberg_refinement, singlet_covering
from rodeo import RodeoFilter
from nucleation import IsingNucleation, schedule, hadamard_all, even_sector_matrix, chain_sector_gap
from bookplot import savefig, plt


# ----------------------------------------------- free fermions for the chain
class GaussianChain:
    """The growth circuit of an open Ising chain in terms of free fermions.

    In the X basis the chain is -sum_j J_j X_j X_{j+1} - h sum_j Z_j.  With the
    Majorana operators c_{2j} = (prod_{l<j} Z_l) X_j and c_{2j+1} = (prod_{l<j} Z_l) Y_j
    of the Jordan-Wigner transformation, Z_j = -i c_{2j} c_{2j+1} and
    X_j X_{j+1} = -i c_{2j+1} c_{2j+2}: every layer of the circuit is a rotation in
    planes of two Majorana operators, and the state is fixed by the real
    antisymmetric covariance matrix G_ab = (i/2) <[c_a, c_b]>, of dimension 2n.
    ``lattice`` is an ``IsingNucleation`` chain and supplies the stages."""

    def __init__(self, lattice):
        if any(j != i + 1 for i, j in lattice.bonds):
            raise ValueError("GaussianChain needs the bonds (i, i + 1) of an open chain")
        self.lat, self.n, self.J, self.h = lattice, lattice.n, lattice.J, lattice.h

    def ground(self, couplings, flip=False):
        """Covariance matrix of the ground state for the given bond couplings.

        The Hamiltonian is (i/4) sum_ab A_ab c_a c_b, and A connects the operators c_{2j}
        with the c_{2j+1} only, through the bidiagonal matrix M of ``chain_modes`` (2h on
        the diagonal, -2 J_j below it).  With the singular-value decomposition
        M = U S V^T the covariance matrix has the blocks -U V^T and its transpose.  The
        mode of lowest energy costs almost nothing in the ordered phase, and the sign of
        its column of U, which decides whether it is occupied and with it the parity,
        is not fixed numerically: flip=True reverses it."""
        M = 2 * self.h * np.eye(self.n) - 2 * np.diag(np.asarray(couplings, dtype=float), -1)
        U, S, Vt = np.linalg.svd(M)
        if flip:
            U[:, -1] *= -1
        Q = U @ Vt
        G = np.zeros((2 * self.n, 2 * self.n))
        G[0::2, 1::2], G[1::2, 0::2] = -Q, Q.T
        return G

    @staticmethod
    def fidelity(G1, G2):
        """|<psi_1|psi_2>|^2 = sqrt(det[(1 - G1 G2)/2]) for two pure Gaussian states."""
        return float(np.sqrt(max(np.linalg.det(0.5 * (np.eye(len(G1)) - G1 @ G2)), 0.0)))

    @staticmethod
    def _rotate(O, a, b, theta):
        """Multiply O from the left by rotations by theta in the disjoint planes (a_i, b_i)."""
        c, s = np.cos(theta), np.sin(theta)
        Oa, Ob = O[a].copy(), O[b].copy()
        O[a], O[b] = c * Oa + s * Ob, c * Ob - s * Oa

    def stage(self, G, k, T, N):
        """Growth stage k with N symmetric product-formula steps, as
        IsingNucleation.grow_stage(order=2): the rotations are accumulated in O and the
        covariance matrix becomes O G O^T."""
        dt = T / N
        sites = np.array(self.lat.active(k))
        bulk = np.array([i for i, _ in self.lat.bulk(k)], dtype=int)
        edge = np.array([i for i, _ in self.lat.edges(k)], dtype=int)
        O = np.eye(2 * self.n)
        self._rotate(O, 2 * sites, 2 * sites + 1, self.h * dt)                 # half a layer of X rotations
        for step in range(N):
            if len(bulk):
                self._rotate(O, 2 * bulk + 1, 2 * bulk + 2, 2 * self.J * dt)
            self._rotate(O, 2 * edge + 1, 2 * edge + 2, 2 * self.J * schedule((step + 0.5) / N) * dt)
            self._rotate(O, 2 * sites, 2 * sites + 1, (2 if step < N - 1 else 1) * self.h * dt)
        return O @ G @ O.T

    def gap(self, k, s):
        """Gap of the even sector of stage k at schedule value s, from the modes of the chain."""
        act, bulk = self.lat.active(k), set(self.lat.bulk(k))
        return chain_sector_gap([self.J if (i, i + 1) in bulk else s * self.J for i in act[:-1]], self.h)

    def seed(self):
        seed_bonds = {b for b in self.lat.bulk(0)}
        return self.ground([self.J if b in seed_bonds else 0.0 for b in self.lat.bonds])

    def grow(self, T, dt=0.05):
        """All stages with time T each; returns the missing overlap with the ground state
        of the complete chain (even parity)."""
        G = self.seed()
        for k in range(1, self.lat.n_stages + 1):
            G = self.stage(G, k, T, max(1, int(np.ceil(T / dt))))
        return 1 - self.target_fidelity(G)

    def target_fidelity(self, G):
        """Overlap with the ground state of the complete chain that has the parity of G."""
        full = [self.J] * (self.n - 1)
        return max(self.fidelity(G, self.ground(full)), self.fidelity(G, self.ground(full, flip=True)))


def chain_in_stages(n, stages, J=1.0, h=0.5):
    return IsingNucleation(n, [(i, i + 1) for i in range(n - 1)], stages, J, h)


def all_at_once(n, J=1.0, h=0.5):
    """All bonds switched on together from |+>^n: one stage that adds n - 1 sites to one."""
    return chain_in_stages(n, [[0], list(range(1, n))], J, h)


# -------------------------------------------- adiabatic paths, small sectors
def growth_evolve(H0, H1, psi, T, n_steps=160):
    """Evolution along H0 + s(u) (H1 - H0), s = sin^2(pi u/2), by exact midpoint slices."""
    psi, dt = psi.astype(complex), T / n_steps
    for j in range(n_steps):
        w, V = np.linalg.eigh(H0 + schedule((j + 0.5) / n_steps) * (H1 - H0))
        psi = V @ (np.exp(-1j * w * dt) * (V.conj().T @ psi))
    return psi


def path_gap(H0, H1, n_s=101):
    """Minimum gap on a sampled grid, as ResolutionRefinement.min_gap."""
    gaps = []
    for u in np.linspace(0, 1, n_s):
        w = np.linalg.eigvalsh(H0 + schedule(u) * (H1 - H0))
        gaps.append(w[1] - w[0])
    return float(min(gaps))


def pairing_growth(k_old, k_new, N, g=1.0):
    """Growth stage of the pairing model in the N-particle sector of k_new levels:
    H0 has the pairing terms that touch a new level switched off, H1 is the full model."""
    full, part = PairingModel(k_new, g=g), PairingModel(k_new, g=g)
    new = 2 * k_old
    for axis in range(4):
        index = [slice(None)] * 4
        index[axis] = slice(new, None)
        part.v[tuple(index)] = 0
    basis, H1 = full.sector_hamiltonian(N)
    return basis, part.sector_hamiltonian(N)[1], H1


def run_stages(hams, psi, T):
    """Consecutive stages hams[i] -> hams[i+1] with equal shares of the total time T."""
    for H0, H1 in zip(hams[:-1], hams[1:]):
        psi = growth_evolve(H0, H1, psi, T / (len(hams) - 1))
    return psi


if __name__ == "__main__":
    J, h, n = 1.0, 0.5, 12
    nuc = IsingNucleation.chain(n, J=J, h=h)
    ramp = all_at_once(n, J, h)
    two = chain_in_stages(n, [[5, 6], [3, 4, 7, 8], [0, 1, 2, 9, 10, 11]], J, h)
    ten = chain_in_stages(n, [[5, 6]] + [[q] for q in (4, 7, 3, 8, 2, 9, 1, 10, 0, 11)], J, h)
    target = nuc.target()

    # ---- the free-fermion circuit against the state vector
    for lat, T in ((nuc, 8.0), (ramp, 30.0), (ten, 4.0)):
        sv = 1 - abs(np.vdot(target, lat.grow(T, int(T / 0.05), order=2))) ** 2
        assert abs(sv - GaussianChain(lat).grow(T, 0.05)) < 1e-9
    print("Free-fermion form of the growth circuit agrees with the state vector (12 sites)")

    # ---- Fig. 7.initialization, left: equal total time on twelve sites
    Ttot = np.array([10, 20, 30, 50, 75, 100, 150, 200])
    cases = [("all bonds at once", ramp, "s--"), ("two stages", two, "^-."),
             ("five stages (Fig. 7.nucleation)", nuc, "o-"), ("ten stages", ten, "v:")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    print(f"\nIsing chain, {n} sites: missing overlap 1 - p at equal total evolution time")
    print("  T_total   " + "   ".join(f"{name.split(' (')[0]:>17s}" for name, _, _ in cases))
    curves = {}
    for name, lat, mk in cases:
        gc = GaussianChain(lat)
        curves[name] = [gc.grow(T / lat.n_stages, 0.05) for T in Ttot]
        a.semilogy(Ttot, curves[name], mk, ms=4, label=name.split(" (")[0])
    for i, T in enumerate(Ttot):
        print(f"  {T:6d}    " + "   ".join(f"{curves[name][i]:17.2e}" for name, _, _ in cases))
    a.set_xlabel("total evolution time"); a.set_ylabel("$1-p$"); a.set_title(f"{n} sites", fontsize=10)
    a.set_ylim(1e-5, 1.5); a.legend(fontsize=8)
    print("  (symmetric steps of 0.05: values below 1e-5 are not converged in the step)")
    gaps = [min(GaussianChain(lat).gap(k, schedule(u)) for k in range(1, lat.n_stages + 1) for u in np.linspace(0, 1, 201))
            for _, lat, _ in cases]
    assert abs(gaps[2] - min(nuc.sector_gap(5, schedule(u)) for u in (0.0, 0.01))) < 1e-3
    print("  minimum gap of the even sector: "
          + ", ".join(f"{name.split(' (')[0]} {g:.3f}" for (name, _, _), g in zip(cases, gaps)))

    # ---- right: against the length of the chain, 20 time units per growth stage
    sizes = [8, 12, 16, 24, 32, 48, 64, 96]
    print("\nMissing overlap against the number of sites (free fermions, step 0.1)")
    print("     n   p of |+>^n   stages   T_total   growth, T = 20 per stage   all at once, same time   all at once, 100 (n/12)^2")
    grown, ramped, scaled, product = [], [], [], []
    for m in sizes:
        lat = IsingNucleation.chain(m, J=J, h=h)
        T_total = 20 * lat.n_stages
        gr = GaussianChain(all_at_once(m, J, h))
        product.append(gr.target_fidelity(gr.seed()))
        grown.append(GaussianChain(lat).grow(20.0, 0.1))
        ramped.append(gr.grow(T_total, 0.1))
        scaled.append(gr.grow(100 * (m / 12) ** 2, 0.1) if m <= 48 else np.nan)
        print(f"  {m:4d}    {product[-1]:.2e}    {lat.n_stages:3d}     {T_total:5d}        {grown[-1]:.2e}                  {ramped[-1]:.2e}"
              f"                 {scaled[-1]:.2e}")
    assert abs(product[1] - nuc.overlap(np.ones(2 ** n) / np.sqrt(2 ** n))) < 1e-9
    b.loglog(sizes, grown, "o-", ms=4, label="growth, $T=20$ per stage")
    b.loglog(sizes, ramped, "s--", ms=4, label="all bonds at once, same total time")
    b.loglog(sizes, scaled, "d:", ms=4, label="all bonds at once, $T=100\\,(n/12)^2$")
    b.set_xlabel("sites $n$"); b.set_ylabel("$1-p$"); b.legend(fontsize=7)
    fig.tight_layout(); savefig(fig, 7, "initialization")
    assert grown[-1] < 0.02 and ramped[-1] > 0.2 and grown[0] > ramped[0]
    slope = (grown[-1] - grown[1]) / (IsingNucleation.chain(sizes[-1]).n_stages - nuc.n_stages)
    print(f"  growth: {slope:.2e} of missing overlap per added stage")

    # ---- filtering: rodeo on the even sector of the twelve-site chain
    Hs, idx = even_sector_matrix(n, nuc.bonds, [J] * (n - 1), h)
    rf = RodeoFilter(Hs, sigma=4.0)
    E0 = rf.w[0]
    to_sector = lambda psi: hadamard_all(psi, n)[idx]
    plus = np.ones(2 ** n) / np.sqrt(2 ** n)
    inputs = [("|+>^12", plus, 0.0), ("seed x |+>^10", nuc.product_start(), 0.0),
              ("all at once, T = 25", ramp.continuum(25), 25.0), ("all at once, T = 50", ramp.continuum(50), 50.0),
              ("all at once, T = 100", ramp.continuum(100), 100.0),
              ("growth, 5 x 5", nuc.continuum(5), 25.0), ("growth, 5 x 10", nuc.continuum(10), 50.0),
              ("growth, 5 x 20", nuc.continuum(20), 100.0), ("growth, 2 x 50", two.continuum(50), 100.0)]
    goal = 1e-4
    print(f"\nRodeo filter (sigma = 4, E = E_0 = {E0:.6f}, gap {rf.w[1] - rf.w[0]:.4f}) on the inputs; goal 1 - F <= {goal}")
    print("  input                  T_prep     p        1-F (M=4)   1-F (M=8)    M*    P_M*     time per accepted state")
    costs = {}
    for name, psi, T_prep in inputs:
        x = to_sector(psi)
        assert abs(np.vdot(x, x) - 1) < 1e-9                       # no weight outside the even sector
        p = abs(rf.V[:, 0] @ x) ** 2
        inf, acc = rf.expected(x, E0, 40)
        M = 0 if 1 - p <= goal else int(np.argmax(inf <= goal)) + 1
        cost = rf.expected_cost(x, E0, M, preparation_cost=T_prep) if M else T_prep
        costs[name] = cost
        print(f"  {name:22s} {T_prep:5.0f}    {p:.4f}    {inf[3]:.1e}     {inf[7]:.1e}     {M:2d}    {acc[M - 1] if M else 1.0:.4f}       {cost:8.1f}")
    assert costs["growth, 5 x 20"] < costs["|+>^12"] / 3

    # ---- the pairing model: refinement, coupling ramp and growth by levels
    print("\nPairing model, k = 2 -> 4 levels, g = 1: missing overlap with the k = 4 ground state")
    print("   N   path                              gap      p(0)      T = 5      T = 10     T = 20")
    for N in (4, 2):
        rr = pairing_refinement(2, 4, N)
        basis, H0, H1 = pairing_growth(2, 4, N)
        w1, V1 = np.linalg.eigh(H1)
        w0, V0 = np.linalg.eigh(H0)
        assert abs(abs(V0[:, 0] @ rr.phi0) - 1) < 1e-10             # the growth starts from the prolonged state
        miss = lambda psi: 1 - abs(np.vdot(V1[:, 0], psi)) ** 2
        rows = [("refinement, buffer 0.6", rr.min_gap(), [1 - rr.overlap(rr.evolve(T)) for T in (5, 10, 20)])]
        if N == 4:
            Hfree = PairingModel(4, g=0.0).sector_hamiltonian(N)[1]
            wf, Vf = np.linalg.eigh(Hfree)
            assert abs(abs(Vf[:, 0] @ rr.phi0) - 1) < 1e-10
            rows.append(("coupling ramp from g = 0", path_gap(Hfree, H1), [miss(growth_evolve(Hfree, H1, Vf[:, 0], T)) for T in (5, 10, 20)]))
        rows.append(("growth, both levels at once", path_gap(H0, H1), [miss(growth_evolve(H0, H1, V0[:, 0], T)) for T in (5, 10, 20)]))
        b3, H0a, H1a = pairing_growth(2, 3, N)
        _, H0b, _ = pairing_growth(3, 4, N)
        P = Prolongation.embedding(b3, basis).matrix
        start3 = np.linalg.eigh(H0a)[1][:, 0]
        two_stage = [miss(growth_evolve(H0b, H1, P @ growth_evolve(H0a, H1a, start3, T / 2), T / 2)) for T in (5, 10, 20)]
        rows.append(("growth, level by level", min(path_gap(H0a, H1a), path_gap(H0b, H1)), two_stage))
        for name, gap, vals in rows:
            print(f"   {N}   {name:32s} {gap:.3f}    {rr.overlap(rr.phi0):.4f}    " + "   ".join(f"{v:.1e}" for v in vals))
        if N == 4:
            assert rows[2][2][1] < 1e-4 < rows[0][2][1]

    # ---- the Heisenberg ring with eight sites: refinement, all bonds, growth by dimers
    m = 8
    states, H = HeisenbergModel(m).sector_matrix()
    w, V = np.linalg.eigh(H)
    sector = lambda bonds: HeisenbergModel(m, bonds=bonds).sector_matrix()[1]
    dimers = [(0, 1), (2, 3), (4, 5), (6, 7)]
    covering = singlet_covering(m, states)
    Hd = sector(dimers)
    assert abs(abs(np.linalg.eigh(Hd)[1][:, 0] @ covering) - 1) < 1e-10
    rr = heisenberg_refinement(m)
    miss = lambda psi: 1 - abs(np.vdot(V[:, 0], psi)) ** 2
    seed_chain = sector([(2, 3), (3, 4), (4, 5), (0, 1), (6, 7)])            # four-site seed and two dimers
    open_chain = sector([(i, i + 1) for i in range(m - 1)])
    seed_state = np.linalg.eigh(seed_chain)[1][:, 0]
    bond_by_bond = [sector(dimers + extra) for extra in ([], [(3, 4)], [(3, 4), (1, 2)], [(3, 4), (1, 2), (5, 6)])] + [H]
    paths = [("refinement, buffer 1", rr.overlap(rr.phi0), rr.min_gap(), lambda T: 1 - rr.overlap(rr.evolve(T))),
             ("all four bonds at once", abs(covering @ V[:, 0]) ** 2, path_gap(Hd, H),
              lambda T: miss(growth_evolve(Hd, H, covering, T))),
             ("growth from 4 sites, 2 stages", abs(seed_state @ V[:, 0]) ** 2,
              min(path_gap(seed_chain, open_chain), path_gap(open_chain, H)),
              lambda T: miss(run_stages([seed_chain, open_chain, H], seed_state, T))),
             ("bond by bond, 4 stages", abs(covering @ V[:, 0]) ** 2,
              min(path_gap(A, B) for A, B in zip(bond_by_bond[:-1], bond_by_bond[1:])),
              lambda T: miss(run_stages(bond_by_bond, covering, T)))]
    print(f"\nHeisenberg ring, {m} sites, S^z = 0 sector (E_0 = {w[0]:.5f}): missing overlap at equal total time")
    print("   path                             gap      p(0)      T = 10     T = 20     T = 40")
    table = {}
    for name, p0, gap, f in paths:
        table[name] = [f(T) for T in (10, 20, 40)]
        print(f"   {name:30s}  {gap:.3f}    {p0:.4f}    " + "   ".join(f"{v:.1e}" for v in table[name]))
    assert abs(table["refinement, buffer 1"][1] - (1 - 0.9981)) < 1e-4       # Table 7.othermodels
