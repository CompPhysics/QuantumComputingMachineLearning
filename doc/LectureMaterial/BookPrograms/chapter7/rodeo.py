"""Chapter 7, Sec. 7.3: the rodeo algorithm.

One cycle is the one-ancilla circuit of Fig. 7.rodeocircuit: Hadamard,
controlled exp(-i H t), phase gate P(E t) on the ancilla, Hadamard,
measurement.  The outcome 0 applies the filter of Eq. (7.filter),

    F(t, E) = (1 + exp(i E t) exp(-i H t)) / 2,

to the system register; an eigenstate |E_j> survives with probability
cos^2((E_j - E) t / 2), Eq. (7.cos2).

``RodeoFilter``  * ``cycle_ancilla``: the circuit on the joint register, gate by gate
                 * ``cycle``: the filter applied directly (the two agree to 1e-15)
                 * ``all_zero_probability``: Eq. (7.allzero) for a given set of times
                 * ``scan``: the energy scan averaged over Gaussian time sets
                 * ``prepare``: fidelity and acceptance against the number of cycles
                 * ``run``: a stochastic run with sampled ancilla outcomes
``gaussian_factor``  the averaged one-cycle survival (1 + exp(-x^2 sigma^2/2))/2, Eq. (7.gaussian)

As a script: the one-qubit tapered pairing Hamiltonian of Eq. (3.tapered) (checks of
Eqs. 7.cos2-7.gaussian, Fig. 7.onequbit), the explicit circuit against the filter on
a random Hamiltonian, a sampled run, and the infidelity bound of Eq. (7.fidelity).
About 5 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from bookplot import savefig, plt
from rodeo_checks import hermitian, state, count


def gaussian_factor(x, sigma):
    """Average of cos^2(x t / 2) over t ~ N(0, sigma^2), Eq. (7.gaussian)."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    return 0.5 * (1 + np.exp(-0.5 * (np.asarray(x) * sigma) ** 2))


class RodeoFilter:
    """The rodeo algorithm for a Hermitian matrix H (any basis, any sector)."""

    def __init__(self, H, sigma=4.0, rng=None, evolution=None):
        self.H = hermitian(H)
        gaussian_factor(0.0, sigma)
        self.sigma = sigma
        self.is_exact = evolution is None
        self.rng = np.random.default_rng(1) if rng is None else rng
        self.w, self.V = np.linalg.eigh(self.H)
        # evolution(t) -> matrix of exp(-i H t); replace it by a product formula to study Trotter errors
        self.evolution = self._exact if evolution is None else evolution

    def _exact(self, t):
        return (self.V * np.exp(-1j * self.w * t)) @ self.V.conj().T

    def times(self, M):
        return self.rng.normal(0.0, self.sigma, size=count(M, "M"))

    # ---- one cycle
    def cycle_ancilla(self, psi, t, E):
        """The circuit on ancilla (first factor) + system.  Returns the normalised system
        states and probabilities of the two ancilla outcomes."""
        psi = state(psi, len(self.H))
        d = len(psi)
        joint = np.kron(np.array([1, 0], dtype=complex), psi)
        Id = np.eye(d)
        joint = np.kron(G.H, Id) @ joint
        U = self.evolution(t)
        cU = np.block([[Id, np.zeros((d, d))], [np.zeros((d, d)), U]])
        joint = cU @ joint
        joint = np.kron(G.phase(E * t), Id) @ joint            # |1> -> e^{iEt} |1>
        joint = np.kron(G.H, Id) @ joint
        out = []
        for a in (0, 1):
            branch = joint[a * d:(a + 1) * d]
            p = float(np.vdot(branch, branch).real)
            out.append((branch / np.sqrt(p) if p > 1e-300 else branch, p))
        return out

    def cycle(self, psi, t, E):
        """Outcome 0: the filter (1 + e^{iEt} e^{-iHt})/2.  Returns (state, probability)."""
        psi = state(psi, len(self.H))
        phi = 0.5 * (psi + np.exp(1j * E * t) * (self.evolution(t) @ psi))
        p = float(np.vdot(phi, phi).real)
        # The zero vector denotes an impossible branch; never divide by zero.
        return (phi / np.sqrt(p) if p > 1e-300 else np.zeros_like(phi)), p

    # ---- many cycles
    def all_zero_probability(self, psi, times, E):
        """P(0...0) for the given times: sum_j |c_j|^2 prod_k cos^2((E_j - E) t_k / 2)."""
        psi = state(psi, len(self.H))
        if not self.is_exact:
            phi = psi.copy()
            for t in times:
                phi = 0.5 * (phi + np.exp(1j * E * t) * (self.evolution(t) @ phi))
            return float(np.vdot(phi, phi).real)
        c2 = np.abs(self.V.conj().T @ psi) ** 2
        f = np.ones_like(self.w)
        for t in times:
            f = f * np.cos(0.5 * (self.w - E) * t) ** 2
        return float(c2 @ f)

    def scan(self, psi, energies, M, n_sets=40):
        """Energy scan: P(0...0)(E) averaged over n_sets Gaussian time sets."""
        count(n_sets, "n_sets", 1)
        state(psi, len(self.H))
        sets = [self.times(M) for _ in range(n_sets)]
        return np.array([np.mean([self.all_zero_probability(psi, ts, E) for ts in sets]) for E in energies])

    def prepare(self, psi, E, M, target, n_sets=200):
        """Infidelity of the accepted runs with `target` and mean acceptance after 1..M cycles.
        A time set that is accepted with probability P contributes to the accepted ensemble
        in proportion to P, so the infidelity is the P-weighted mean over time sets."""
        count(M, "M"); count(n_sets, "n_sets", 1)
        psi, target = state(psi, len(self.H)), state(target, len(self.H))
        infid, acc = np.zeros(M), np.zeros(M)
        for _ in range(n_sets):
            phi, P = psi.astype(complex), 1.0
            for k, t in enumerate(self.times(M)):
                phi, p = self.cycle(phi, t, E)
                P *= p
                if P <= 1e-300:
                    break
                infid[k] += P * (1 - abs(np.vdot(target, phi)) ** 2)
                acc[k] += P
        ratio = np.full(M, np.nan)
        np.divide(infid, acc, out=ratio, where=acc > 0)
        return ratio, acc / n_sets

    def expected(self, psi, E, M, target_energy=None):
        """Exact Gaussian accepted-ensemble statistics for ideal exp(-iHt).

        Fidelity is with the entire eigenspace at target_energy (default:
        eigenvalue nearest E), including degeneracies. E is the filter setting;
        target_energy can differ to study detuning. M=0 returns empty arrays.
        Custom evolutions must use prepare/scan, not this spectral formula.
        """
        count(M, "M")
        psi = state(psi, len(self.H))
        if not self.is_exact:
            raise ValueError("expected assumes exact exp(-iHt); use prepare for a custom evolution")
        if not np.isfinite(E):
            raise ValueError("E must be finite")
        target_energy = self.w[np.argmin(abs(self.w - E))] if target_energy is None else target_energy
        target = np.isclose(self.w, target_energy, atol=1e-10, rtol=0)
        if not np.any(target):
            raise ValueError("target_energy must identify an eigenspace of H")
        c2 = np.abs(self.V.conj().T @ psi) ** 2
        f = gaussian_factor(self.w - E, self.sigma)
        with np.errstate(divide="ignore"):
            logs = np.log(c2)[None, :] + np.arange(1, M + 1)[:, None] * np.log(f)
        maxima = np.max(logs, axis=1)
        weights = np.exp(logs - maxima[:, None])
        norms = weights.sum(axis=1)
        acceptance = np.exp(maxima) * norms
        # Sum unwanted weights directly to avoid cancellation near fidelity one.
        return weights[:, ~target].sum(axis=1) / norms, acceptance

    def expected_cost(self, psi, E, M, preparation_cost=0.0):
        """Ideal Gaussian evolution time per accepted output with immediate restart.

        preparation_cost has the same time units; P_0=1. Gaussian times are
        redrawn on each attempt. This excludes energy-scan and gate synthesis costs.
        """
        count(M, "M")
        if not np.isfinite(preparation_cost) or preparation_cost < 0:
            raise ValueError("preparation_cost must be finite and nonnegative")
        _, pm = self.expected(psi, E, M)
        if M == 0:
            return preparation_cost
        if pm[-1] == 0:
            return np.inf
        return (preparation_cost + self.sigma * np.sqrt(2 / np.pi) * (1 + pm[:-1].sum())) / pm[-1]

    def run(self, psi, E, M):
        """One run as on a device: every ancilla outcome is sampled.  Returns (outcomes, state)."""
        phi, record = state(psi, len(self.H)).copy(), []
        for t in self.times(M):
            (phi0, p0), (phi1, p1) = self.cycle_ancilla(phi, t, E)
            a = int(self.rng.random() > p0)
            record.append(a)
            phi = phi1 if a else phi0
        return record, phi


def infidelity_bound(p, M, gap_sigma=np.inf):
    """(1-p)/p f^M with f = (1 + exp(-(gap sigma)^2/2))/2, Eq. (7.fidelity); f = 1/2 when
    sigma is large against the inverse gap to the nearest level that carries weight."""
    if not 0 < p <= 1 or gap_sigma < 0:
        raise ValueError("require 0 < p <= 1 and nonnegative gap_sigma")
    return np.minimum(1.0, (1 - p) / p * gaussian_factor(gap_sigma, 1.0) ** np.asarray(M))


if __name__ == "__main__":
    rng = np.random.default_rng(8)

    # ---- one qubit: the tapered two-level pairing Hamiltonian of Eq. (3.tapered),
    # H = I/2 + Z - X/2 with eigenvalues (1 -+ sqrt 5)/2
    H1 = np.array([[1.5, -0.5], [-0.5, -0.5]])                 # I/2 + Z - X/2
    rf = RodeoFilter(H1, sigma=3.0, rng=rng)
    E0, E1 = rf.w
    print(f"One-qubit Hamiltonian: E0 = {E0:.6f}, E1 = {E1:.6f}")
    ground, excited = rf.V[:, 0], rf.V[:, 1]

    # Eq. (7.cos2): an eigenstate survives one cycle with probability cos^2((E_j - E) t / 2)
    t, E = 1.7, 0.3
    (s0, p0), (s1, p1) = rf.cycle_ancilla(excited, t, E)
    print(f"  excited state, t = {t}, E = {E}: P(0) = {p0:.12f},  cos^2 = {np.cos(0.5 * (E1 - E) * t) ** 2:.12f}")
    assert abs(p0 - np.cos(0.5 * (E1 - E) * t) ** 2) < 1e-13 and abs(p0 + p1 - 1) < 1e-13

    # the explicit circuit against the filter, on a random 16-dimensional Hamiltonian
    A = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    big = RodeoFilter(A + A.conj().T, sigma=2.0, rng=rng)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16); psi /= np.linalg.norm(psi)
    (c0, q0), _ = big.cycle_ancilla(psi, 0.83, -1.1)
    f0, r0 = big.cycle(psi, 0.83, -1.1)
    print(f"  circuit against filter, 16 x 16 random H: |dpsi| = {np.linalg.norm(c0 - f0):.1e}, |dP| = {abs(q0 - r0):.1e}")
    assert np.linalg.norm(c0 - f0) < 1e-13 and abs(q0 - r0) < 1e-13

    # Eq. (7.gaussian): the Gaussian average of one cycle
    x = E1 - E0
    ts = rng.normal(0, 3.0, size=200000)
    print(f"  Gaussian average of cos^2(x t/2), x = E1 - E0: sampled {np.mean(np.cos(0.5 * x * ts) ** 2):.4f}, "
          f"formula {gaussian_factor(x, 3.0):.4f}")

    # ---- Fig. 7.onequbit: energy scans of |+> for M = 1, 3, 6 and the formula
    psi = np.array([1.0, 1.0]) / np.sqrt(2)                       # |+>
    c2 = np.abs(rf.V.T @ psi) ** 2
    energies = np.linspace(-2.5, 3.5, 241)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for M, col in ((1, "C0"), (3, "C1"), (6, "C3")):
        a.plot(energies, rf.scan(psi, energies, M, n_sets=300), col, label=f"$M={M}$")
        formula = sum(c2[j] * gaussian_factor(rf.w[j] - energies, 3.0) ** M for j in range(2))
        a.plot(energies, formula, col, ls=":", lw=1)
    for Ej in rf.w:
        a.axvline(Ej, color="k", lw=0.5, ls="--")
    a.set_xlabel("target energy $E$"); a.set_ylabel("$P_{0^M}(E)$"); a.legend()
    a.set_title(f"input $|+\\rangle$: weights {c2[0]:.3f}, {c2[1]:.3f}")
    print(f"  input |+>: weights {c2[0]:.4f} (ground) and {c2[1]:.4f}; peak heights -> the weights as M grows")
    for M in (1, 3, 6, 10):
        print(f"    M = {M:2d}: P(E0) = {c2[0] + c2[1] * gaussian_factor(x, 3.0) ** M:.4f}, "
              f"P(E1) = {c2[1] + c2[0] * gaussian_factor(x, 3.0) ** M:.4f}, background 2^-M = {2.0 ** -M:.4f}")

    # preparation of the ground state from |+>: infidelity against the bound
    M = 10
    infid, acc = rf.prepare(psi, E0, M, ground, n_sets=2000)
    exact_inf, exact_acc = rf.expected(psi, E0, M)
    b.semilogy(range(1, M + 1), infid, "o", ms=4, label="2000 sampled time sets")
    b.semilogy(range(1, M + 1), exact_inf, "C0-", lw=1, label="Gaussian average, Eq. (7.PM)")
    b.semilogy(range(1, M + 1), infidelity_bound(c2[0], np.arange(1, M + 1)), "k:", label="$\\frac{1-p}{p}2^{-M}$")
    b.set_xlabel("cycles $M$"); b.set_ylabel("$1-\\mathcal{F}_M$"); b.legend()
    b.set_title(f"acceptance $\\to p={c2[0]:.3f}$")
    fig.tight_layout(); savefig(fig, 7, "onequbit")
    print("\n   M   infidelity (sampled, exact average, bound)      acceptance (sampled, exact)")
    for k in range(M):
        print(f"  {k + 1:2d}   {infid[k]:.3e}   {exact_inf[k]:.3e}   {infidelity_bound(c2[0], k + 1):.3e}        {acc[k]:.4f}   {exact_acc[k]:.4f}")
    assert np.all(exact_inf <= infidelity_bound(c2[0], np.arange(1, M + 1)) * (1 + 1e-6))
    assert abs(acc[-1] - c2[0]) < 0.02

    # ---- a run as on a device
    print("\nSampled runs at E = E0 (M = 6): ancilla record, fidelity with the ground state")
    accepted = 0
    for r in range(8):
        rec, phi = rf.run(psi, E0, 6)
        ok = not any(rec); accepted += ok
        print(f"  {''.join(map(str, rec))}  {'accepted' if ok else 'rejected'}  F = {abs(ground @ phi) ** 2:.6f}")
    n_runs = 4000
    hits = sum(not any(rf.run(psi, E0, 6)[0]) for _ in range(n_runs))
    print(f"  accepted fraction over {n_runs} runs: {hits / n_runs:.3f}  (Eq. 7.PM: {exact_acc[5]:.3f}; p = {c2[0]:.3f})")
