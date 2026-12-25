"""Chapter 7, Sec. 7.7.6: optimized nucleation.

The growth circuit of ``nucleation.py`` with its angles as variational
parameters, Eq. (7.optimizednucleation): in every layer of a stage one angle
theta for the bulk bonds, one angle phi for the bonds that are being switched
on and one angle lambda for the rotations about X.  The parameters start from
the product-formula values of a short growth (a warm start), are optimized
stage by stage on the energy of the lattice reached so far, and finally all
together on the energy of the complete chain.

``LayeredAnsatz``   states of the form prod_l exp(i lambda_l sum_q X_q)
                    exp(i sum_g x_lg D_g) |psi_0> with diagonal generators
                    D_g, their energy and its gradient by one backward sweep
``hva``             the Hamiltonian-variational ansatz of Eq. (6.hva) for the
                    Ising chain, from |+>^n, two angles per layer
``optimized_nucleation``  the staged optimization

As a script, for the twelve-site chain at J = 1, h = 1/2: the gradient
against finite differences, the growth circuit with fixed angles (first-order
and symmetric steps, best time per stage for every number of steps), the
Hamiltonian-variational ansatz and optimized nucleation, as energy error per
site and missing overlap against the number of CNOT gates
(Table 7.optimized, Fig. 7.optimized).  About forty seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
from optimize import minimize, numerical_gradient
from nucleation import IsingNucleation, schedule, even_sector_matrix
from bookplot import savefig, plt


class LayeredAnsatz:
    """|psi(x)> = prod_l exp(i lambda_l sum_q X_q) exp(i sum_g x_lg D_lg) |psi_0>.

    layers   for every layer the list of its diagonal generators D_lg (arrays
             of length 2^n); the parameters of a layer are its x_lg followed
             by lambda_l
    The energy is that of H = diag(H_diagonal) - h sum_q X_q."""

    def __init__(self, n, psi0, layers, h):
        self.n, self.psi0, self.layers, self.h = n, np.asarray(psi0, dtype=complex), layers, h
        self.n_params = sum(len(g) + 1 for g in layers)
        # operators that are the same on every qubit are applied to three blocks of qubits
        m = n // 3
        self.blocks = (m, n - 2 * m, m)
        self.dims = tuple(2 ** q for q in self.blocks)
        X = np.array([[0.0, 1.0], [1.0, 0.0]])

        def x_sum_matrix(q):
            S = np.zeros((2 ** q, 2 ** q))
            for j in range(q):
                S += np.kron(np.kron(np.eye(2 ** j), X), np.eye(2 ** (q - j - 1)))
            return S
        self.sx = [x_sum_matrix(q) for q in self.blocks]

    def _block(self, M, psi, which):
        """The matrix M on block `which` (0, 1 or 2) of the register, identity elsewhere."""
        d1, d2, d3 = self.dims
        if which == 0:
            return (M @ psi.reshape(d1, d2 * d3)).reshape(-1)
        if which == 2:
            return (psi.reshape(d1 * d2, d3) @ M.T).reshape(-1)
        t = psi.reshape(d1, d2, d3).transpose(1, 0, 2).reshape(d2, d1 * d3)
        return (M @ t).reshape(d2, d1, d3).transpose(1, 0, 2).reshape(-1)

    def x_sum(self, psi):
        """sum_q X_q |psi>."""
        return sum(self._block(S, psi, which) for which, S in enumerate(self.sx))

    def x_layer(self, psi, a):
        """exp(i a sum_q X_q) |psi>: the same rotation on every qubit."""
        r = np.array([[np.cos(a), 1j * np.sin(a)], [1j * np.sin(a), np.cos(a)]])
        R = {0: np.ones((1, 1))}
        for q in range(1, max(self.blocks) + 1):
            R[q] = np.kron(R[q - 1], r)
        for which, q in enumerate(self.blocks):
            psi = self._block(R[q], psi, which)
        return psi

    def state(self, x):
        psi, i = self.psi0, 0
        for gens in self.layers:
            phase = sum(x[i + j] * g for j, g in enumerate(gens))
            psi = self.x_layer(np.exp(1j * phase) * psi, x[i + len(gens)])
            i += len(gens) + 1
        return psi

    def energy(self, x, H_diagonal):
        psi = self.state(x)
        return float(np.real(np.vdot(psi, H_diagonal * psi - self.h * self.x_sum(psi))))

    def gradient(self, x, H_diagonal):
        """All derivatives of the energy from one forward and one backward sweep: with
        |chi> = H|psi> carried backwards through the circuit, the derivative with respect
        to the angle of exp(i x G) is -2 Im <chi|G|psi> just after that gate."""
        psi = self.state(x)
        chi = H_diagonal * psi - self.h * self.x_sum(psi)
        g, i = np.zeros(self.n_params), self.n_params
        for gens in reversed(self.layers):
            i -= len(gens) + 1
            a = x[i + len(gens)]
            g[i + len(gens)] = -2 * np.imag(np.vdot(chi, self.x_sum(psi)))
            psi, chi = self.x_layer(psi, -a), self.x_layer(chi, -a)
            for j, G in enumerate(gens):
                g[i + j] = -2 * np.imag(np.vdot(chi, G * psi))
            undo = np.exp(-1j * sum(x[i + j] * G for j, G in enumerate(gens)))
            psi, chi = undo * psi, undo * chi
        return g

    def minimize(self, x0, H_diagonal, free=None, maxiter=1000):
        """BFGS on the energy; `free` is a slice of the parameters that are varied."""
        x0 = np.array(x0, dtype=float)
        free = slice(0, len(x0)) if free is None else free

        def full(y):
            x = x0.copy()
            x[free] = y
            return x
        y, f, it = minimize(lambda y: self.energy(full(y), H_diagonal), x0[free],
                            grad=lambda y: self.gradient(full(y), H_diagonal)[free], tol=1e-12, maxiter=maxiter)
        return full(y), f, it


def bond_diagonals(lattice):
    """Z_i Z_j of every bond as a diagonal of the full register (qubit 0 leftmost)."""
    n = lattice.n
    idx = np.arange(2 ** n)
    z = [1 - 2 * ((idx >> (n - 1 - q)) & 1) for q in range(n)]
    return {b: (z[b[0]] * z[b[1]]).astype(float) for b in lattice.bonds}


def full_start(lattice):
    """The seed state times |+> on all other sites, on the register of the complete lattice."""
    return lattice.product_start()


def hva(lattice, p, T=None):
    """Hamiltonian-variational ansatz with p layers from |+>^n, warm start from a ramp of
    all bonds with the total time T (default p/2).  Returns (ansatz, x, energy, iterations)."""
    zz = bond_diagonals(lattice)
    total = sum(zz.values())
    H_diag = -lattice.J * total
    plus = np.ones(2 ** lattice.n) / np.sqrt(2 ** lattice.n)
    ans = LayeredAnsatz(lattice.n, plus, [[total]] * p, lattice.h)
    dt = (0.5 * p if T is None else T) / p
    x0 = np.ravel([[lattice.J * schedule((l + 0.5) / p) * dt, lattice.h * dt] for l in range(p)])
    x, f, it = ans.minimize(x0, H_diag)
    return ans, x, f, it


def optimized_nucleation(lattice, L, step=1.0, polish=True, maxiter=200):
    """Growth circuit with L layers per stage and the angles (theta, phi, lambda) of every
    layer as parameters.  Warm start: the product formula with the given step; then every
    stage is optimized on the energy of its own lattice, and with polish=True all angles
    on the energy of the complete lattice.  Returns (ansatz, x, energies, iterations) with
    the energies after the warm start, the staged optimization and the polish."""
    zz = bond_diagonals(lattice)
    zero = np.zeros(2 ** lattice.n)
    layers, x0, stage_H = [], [], []
    for k in range(1, lattice.n_stages + 1):
        zb = sum((zz[b] for b in lattice.bulk(k)), zero)
        ze = sum((zz[b] for b in lattice.edges(k)), zero)
        stage_H.append(-lattice.J * (zb + ze))
        for l in range(L):
            layers.append([zb, ze])
            x0 += [lattice.J * step, lattice.J * schedule((l + 0.5) / L) * step, lattice.h * step]
    ans = LayeredAnsatz(lattice.n, full_start(lattice), layers, lattice.h)
    x, its = np.array(x0), 0
    energies = [ans.energy(x, stage_H[-1])]
    for k in range(1, lattice.n_stages + 1):
        part = LayeredAnsatz(lattice.n, ans.psi0, layers[:k * L], lattice.h)
        y, _, it = part.minimize(x[:3 * L * k], stage_H[k - 1], free=slice(3 * L * (k - 1), 3 * L * k), maxiter=maxiter)
        x[:3 * L * k] = y
        its += it
    energies.append(ans.energy(x, stage_H[-1]))
    if polish:
        x, f, it = ans.minimize(x, stage_H[-1], maxiter=maxiter)
        its += it
        energies.append(f)
    return ans, x, energies, its


if __name__ == "__main__":
    J, h, n = 1.0, 0.5, 12
    nuc = IsingNucleation.chain(n, J=J, h=h)
    target = nuc.target()
    E0 = np.linalg.eigvalsh(even_sector_matrix(n, nuc.bonds, [J] * (n - 1), h)[0])[0]
    miss = lambda psi: 1 - abs(np.vdot(target, psi)) ** 2
    per_layer = nuc.cnots(1)                                    # CNOT gates of one layer in every stage
    print(f"Ising chain, {n} sites, J = {J}, h = {h}: E_0 = {E0:.6f}; {per_layer} CNOT gates per layer of all stages")

    # ---- the gradient of the backward sweep against central differences
    zz = bond_diagonals(nuc)
    gens = [sum(zz[b] for b in nuc.bulk(2)), sum(zz[b] for b in nuc.edges(2))]
    test = LayeredAnsatz(n, full_start(nuc), [gens, gens], h)
    H_diag = -J * sum(zz.values())
    x = np.array([0.3, 0.2, 0.4, 0.1, 0.5, 0.25])
    err = np.abs(test.gradient(x, H_diag) - numerical_gradient(lambda y: test.energy(y, H_diag), x)).max()
    print(f"  gradient of the backward sweep against central differences: {err:.1e}")
    assert err < 1e-6
    full = sum(-J * zz[b] for b in nuc.bonds)
    Hpsi = full * target - h * test.x_sum(target)
    assert abs(np.vdot(target, Hpsi) - E0) < 1e-9

    # ---- fixed angles: the growth circuit of Sec. 7.7.1, best time per stage for every N
    print("\nGrowth circuit with fixed angles: best time per stage T for N steps per stage")
    print("    N   CNOTs    first order: T   1 - p        symmetric: T   1 - p")
    fixed = {1: [], 2: []}
    Ns = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
    for N in Ns:
        row = []
        for order in (1, 2):
            best = min((miss(nuc.grow(T, N, order=order)), T) for T in np.arange(2.0, 30.5, 2.0))
            fixed[order].append(best[0])
            row.append(best)
        print(f"  {N:3d}   {N * per_layer:5d}        {row[0][1]:5.1f}       {row[0][0]:.2e}        {row[1][1]:5.1f}       {row[1][0]:.2e}")

    # ---- the Hamiltonian-variational ansatz from |+>^n
    print("\nVariational states for the same chain")
    print("  ansatz                     parameters   CNOTs   (E - E_0)/n     1 - p      iterations")
    results = {"hva": [], "on": []}
    for p in (3, 6, 9, 12):
        ans, x, f, it = hva(nuc, p)
        results["hva"].append((2 * (n - 1) * p, (f - E0) / n, miss(ans.state(x))))
        print(f"  HVA, {p:2d} layers             {ans.n_params:6d}      {2 * (n - 1) * p:4d}     {(f - E0) / n:.2e}     {results['hva'][-1][2]:.2e}      {it}")
        assert f >= E0 - 1e-9

    # ---- optimized nucleation: several warm starts, the lowest energy is kept
    print("\nOptimized nucleation: warm starts from the product formula with different steps")
    print("    L   step   parameters   CNOTs   warm start   staged     polished: (E - E_0)/n   1 - p     iterations")
    starts = {1: (1.0, 1.5), 2: (0.5, 1.0, 1.5), 3: (1.0, 1.5)}
    spread = {}
    for L in (1, 2, 3):
        runs = []
        for step in starts[L]:
            ans, x, energies, it = optimized_nucleation(nuc, L, step=step, maxiter=200)
            e = [(v - E0) / n for v in energies]
            runs.append((e[-1], miss(ans.state(x))))
            print(f"    {L}   {step:.1f}     {ans.n_params:4d}        {per_layer * L:4d}    {e[0]:.2e}    {e[1]:.2e}       {e[2]:.2e}          {runs[-1][1]:.2e}     {it}")
            assert energies[-1] >= E0 - 1e-9 and energies[-1] <= energies[1] + 1e-12
        best = min(runs)
        spread[L] = (min(r[1] for r in runs), max(r[1] for r in runs))
        results["on"].append((per_layer * L, best[0], best[1]))
    print("  lowest energy of the warm starts: "
          + "; ".join(f"L = {L}: (E - E_0)/n = {r[1]:.2e}, 1 - p = {r[2]:.2e}" for L, r in zip((1, 2, 3), results["on"])))
    print("  range of 1 - p over the warm starts: "
          + "; ".join(f"L = {L}: {lo:.1e} to {hi:.1e}" for L, (lo, hi) in spread.items()))
    assert spread[3][1] < 1e-3 < spread[1][0] and results["on"][2][2] < results["hva"][-1][2]

    # ---- Fig. 7.optimized
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    cn = np.array(Ns) * per_layer
    b.loglog(cn, fixed[1], "s--", ms=4, color="0.5", label="fixed angles, first order")
    b.loglog(cn, fixed[2], "^:", ms=4, color="0.3", label="fixed angles, symmetric")
    for key, mk, lab in (("hva", "d-", "Hamiltonian-variational"), ("on", "o-", "optimized nucleation")):
        c, e, m = np.array(results[key]).T
        a.semilogy(c, e, mk, ms=5, label=lab)
        b.loglog(c, m, mk, ms=5, label=lab)
    b.vlines([per_layer * L for L in spread], [lo for lo, _ in spread.values()], [hi for _, hi in spread.values()],
             color="C1", lw=3, alpha=0.35)                       # range over the warm starts
    a.set_xlabel("CNOT gates"); a.set_ylabel("$(E-E_0)/n$"); a.legend(fontsize=8)
    b.set_xlim(50, 5000); b.set_xlabel("CNOT gates"); b.set_ylabel("$1-p$"); b.legend(fontsize=7)
    fig.tight_layout(); savefig(fig, 7, "optimized")
