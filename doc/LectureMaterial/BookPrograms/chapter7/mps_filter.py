"""Section 7.7.8. Rodeo with a fresh signed integer time on each cycle.

The controlled operation is a power of a single unitary. The exact and
digital calculations sample the same time grid. All output diagnostics
refer to the original Hamiltonian, even for approximate evolution.
"""

import numpy as np

from rodeo_checks import count, hermitian, state


def _real(x, name):
    if (not np.isscalar(x) or isinstance(x, (bool, np.bool_)) or
            not np.isrealobj(x) or not isinstance(x, (int, float, np.number)) or
            not np.isfinite(x)):
        raise ValueError(f"{name} must be a finite real scalar")
    return float(x)


class Filter:
    """Filter a small dense sector in the basis of H.

    step(dt) must return one unitary including its absolute phase. Its
    adjoint implements the corresponding step for negative time. Charge
    step_cost CNOTs per controlled step, with no merging across steps.
    The default exact propagator has no assigned gate decomposition.
    """

    def __init__(self, H, step=None, step_cost=0, dt=.125):
        self.H = hermitian(H).astype(complex)
        self.dt = _real(dt, "dt")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        self.step_cost = count(step_cost, "step_cost")
        self.E, self.V = np.linalg.eigh(self.H)
        self.ground = np.isclose(self.E, self.E[0], rtol=0, atol=1.e-10)
        if step is None:
            if self.step_cost:
                raise ValueError("Supply a step circuit when charging a gate cost")
            self.U = (self.V * np.exp(-1j*self.E*self.dt)) @ self.V.conj().T
        else:
            if not callable(step) or not self.step_cost:
                raise ValueError("Supply step(dt) and its positive controlled CNOT count")
            self.U = np.asarray(step(self.dt), dtype=complex)
            if (self.U.shape != self.H.shape or not np.isfinite(self.U).all() or
                    not np.allclose(self.U.conj().T @ self.U, np.eye(len(self.H)),
                                    rtol=0, atol=1.e-11)):
                raise ValueError("step(dt) must be unitary in the basis of H")

    def _branches(self, target, K):
        """The 2K ancilla-zero operators in order +1,...,+K,-1,...,-K."""
        target = _real(target, "target")
        K = count(K, "K", 1)
        I = np.eye(len(self.H))
        base = np.exp(1j*target*self.dt) * self.U
        power = I
        positive = []
        for _ in range(K):
            power = base @ power
            positive.append((I+power)/2)
        F = np.array(positive)
        return np.concatenate((F, F.conj().transpose(0, 2, 1)))

    def history(self, psi, target, max_cycles=30, K=32, prep=0):
        """Averaged postselection for each stopping length, including zero.

        The signed times are independent, with magnitudes uniform on
        dt, ..., K*dt. 'prep' is the CNOT cost paid on *every* attempt.
        Calls, grid steps, absolute evolution time and CNOTs are means
        per accepted state under immediate restart after the first failure.
        For exact propagation cnot is unpriced (NaN) beyond zero cycles.
        """
        psi = state(psi, len(self.H))
        max_cycles = count(max_cycles, "max_cycles")
        prep = count(prep, "prep")
        F = self._branches(target, K)
        Fdag = F.conj().transpose(0, 2, 1)
        mean_k = (K+1)/2
        rho = np.outer(psi, psi.conj())
        P, reached = 1., 0.
        rows = []
        for m in range(max_cycles+1):
            if P > 0:
                populations = (self.V.conj().T @ rho @ self.V).diagonal().real
                fidelity = float(np.clip(populations[self.ground].sum(), 0., 1.))
                error = float(populations @ (self.E-self.E[0]))
                attempts, calls = 1/P, reached/P
            else:
                fidelity = error = np.nan
                attempts = calls = np.inf
            steps = mean_k*calls
            cnots = prep if m == 0 else np.nan
            if self.step_cost:
                cnots = prep*attempts + self.step_cost*steps if P else np.inf
            rows.append(dict(cycles=m, acceptance=P, fidelity=fidelity, error=error,
                             attempts=attempts, calls=calls, steps=steps,
                             time=self.dt*steps, cnot=cnots))
            if m == max_cycles or P == 0:
                continue
            # P is the probability that the next cycle is actually reached.
            reached += P
            # Average the unnormalized branches *before* conditioning. Keep
            # coherences, since the digital unitary need not commute with H.
            branch = (F @ rho @ Fdag).mean(axis=0)
            prob = float(np.trace(branch).real)
            if prob <= 1.e-26:  # zero branch up to amplitude roundoff
                P = 0.
            else:
                P *= min(prob, 1.)
                rho = (branch + branch.conj().T)/(2*prob)
        return rows

    def sample(self, psi, target, cycles, attempts, seed=17, K=32):
        """Draw time choices and ancilla outcomes, discarding failed attempts.

        Fidelity and error are simulator diagnostics on surviving states.
        Costs count all executed cycles, including failures. An empty sample
        of survivors gives undefined conditional diagnostics and infinite
        cost per accepted state.
        """
        psi = state(psi, len(self.H))
        cycles = count(cycles, "cycles")
        attempts = count(attempts, "attempts", 1)
        F = self._branches(target, K)
        rng = np.random.default_rng(seed)
        live = np.tile(psi, (attempts, 1))
        calls = steps = 0
        for _ in range(cycles):
            if not len(live):
                break
            choice = rng.integers(len(F), size=len(live))
            calls += len(live)
            steps += int((1 + choice % K).sum())
            # Group rows by time so we never allocate one matrix per attempt.
            for j in np.unique(choice):
                mask = choice == j
                live[mask] = live[mask] @ F[j].T
            prob = (abs(live)**2).sum(axis=1)
            ok = rng.random(len(live)) < prob
            live = live[ok]/np.sqrt(prob[ok, None])
        n = len(live)
        fidelity = error = np.nan
        if n:
            populations = (abs(live @ self.V.conj())**2).mean(axis=0)
            fidelity = float(np.clip(populations[self.ground].sum(), 0., 1.))
            error = float(populations @ (self.E-self.E[0]))
        return dict(accepted=n, acceptance=n/attempts, fidelity=fidelity, error=error,
                    calls=calls/n if n else np.inf, steps=steps/n if n else np.inf)


def self_test():
    """Two levels. The unwanted component survives with mean probability 1/4."""
    H = np.diag([0., np.pi/2])
    psi = np.sqrt([.3, .7])
    exact = Filter(H, dt=1.)
    digital = Filter(H, lambda dt: np.diag([1., np.exp(-1j*dt*np.pi/2)]), 5, dt=1.)
    rows = digital.history(psi, 0., 4, K=2, prep=3)
    survival = .3 + .7 * .25**np.arange(5)
    for m, row in enumerate(rows):
        calls = sum(survival[:m])/survival[m]
        fidelity = .3/survival[m]
        np.testing.assert_allclose(
            [row[k] for k in ("acceptance", "fidelity", "error", "calls", "time", "cnot")],
            [survival[m], fidelity, (1-fidelity)*np.pi/2, calls, 1.5*calls,
             3/survival[m]+7.5*calls], atol=1.e-12)
    sampled = exact.sample(psi, 0., 4, 20000, K=2)
    assert abs(sampled["acceptance"]-survival[4]) < .02
    assert abs(sampled["fidelity"]-rows[4]["fidelity"]) < .01
    assert abs(sampled["calls"]-rows[4]["calls"]) < .4
    detuned = exact.history(psi, np.pi/2, 2, K=2)[-1]
    np.testing.assert_allclose(detuned["acceptance"], .7+.3*.25**2)
    dead = exact.history([1, 0], np.pi, 2, K=1)[-1]
    assert dead["acceptance"] == 0 and np.isnan(dead["fidelity"])


if __name__ == "__main__":
    self_test()
    print("Signed-grid filtering checks passed.")
