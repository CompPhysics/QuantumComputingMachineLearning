"""Common finite-shot experiments for the four model laboratories.

Each trial reports one energy, charging for all training and measured
ancilla outcomes, including rejected probes. The dynamical model supplies
the input state, step matrix and controlled-gate count. Only score()
diagonalizes the physical Hamiltonian, after the estimates are collected.
"""
from math import comb
from pathlib import Path
import csv
import numpy as np

PERIOD = 14.
TAU = 2*np.pi / PERIOD
SUBSTEPS = 8
DT = TAU / SUBSTEPS
_SCALE = 128  # a label is an offset from the search midpoint in units of 1/128
_GRIDS = ((64, 4), (16, 6), (4, 8), (1, 10))

TRIALS = 1000
SEED = 20261224
TOLERANCE = 0.01
TARGET = 0.95
READOUT = 200_000  # per basis, in addition to VQE training


def positive(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("expected a positive integer")
    return int(n)


class Spectroscopy:
    """Two-unit search window and a separate signed QPE phase origin.

    The Fourier and rodeo methods search [midpoint-1, midpoint+1].
    A clock reads on the branch of width PERIOD centered at center.
    Neither constant depends on the reference eigenvalue.
    """

    def __init__(self, model, midpoint, center):
        self.model = model
        self.midpoint = float(midpoint)
        self.center = float(center)

    def time_states(self, count, substeps=SUBSTEPS):
        """Rows are U^k REF. Holding tau fixed isolates the splitting error."""
        count, r = positive(count), positive(substeps)
        U = np.linalg.matrix_power(self.model.step(TAU/r), r)
        states = np.empty((count, len(self.model.REF)), complex)
        states[0] = self.model.REF
        for k in range(1, count):
            states[k] = U @ states[k-1]
        return states

    def time_series(self, trials, rng, samples=128, shots=4, substeps=SUBSTEPS):
        """Hann-weighted Fourier peak in the prior window, Chapter 4.

        k=0 is known. All other times and both quadratures cost shots.
        Grid spacing is 0.001, not the physical resolution of two peaks.
        """
        trials, K, S = positive(trials), positive(samples), positive(shots)
        if K < 3:
            raise ValueError("need at least three samples")
        amplitude = self.time_states(K, substeps) @ self.model.REF.conj()

        def quadrature(mu):
            p = np.clip((1 + mu[1:])/2, 0., 1.)
            return 2*rng.binomial(S, p, size=(trials, K-1))/S - 1

        observed = np.ones((trials, K), complex)
        observed[:, 1:] = quadrature(amplitude.real) + 1j*quadrature(amplitude.imag)
        k = np.arange(K)
        weights = np.sin(np.pi * (k + .5)/K)**2
        grid = np.linspace(self.midpoint-1, self.midpoint+1, 2001)
        kernel = np.exp(1j * np.outer(k*TAU, grid)) * (weights/weights.sum())[:, None]
        peak = np.empty(trials)
        for a in range(0, trials, 128):
            spectra = observed[a:a+128] @ kernel
            peak[a:a+128] = grid[np.argmax(np.abs(spectra), axis=1)]
        return dict(energy=peak, shots=2*S*(K-1), steps=S*substeps*K*(K-1),
                    max_steps=substeps*(K-1), grid=grid, spectrum=np.abs(observed[0] @ kernel))

    def clock(self, bits=10, substeps=SUBSTEPS, center=None):
        """Simulate the inverse QFT on the clock without diagonalization.

        Centering places the relevant spectrum inside a signed phase branch.
        The control phases from the constant term of H must be included.
        """
        center = self.center if center is None else float(center)
        m = positive(bits)
        if m > 18:
            raise ValueError("this small simulator supports at most 18 clock qubits")
        n = 2**m
        x = np.arange(n)
        history = self.time_states(n, substeps) * np.exp(1j*center*TAU*x)[:, None]
        joint = np.fft.fft(history, axis=0) / n
        probability = np.sum(np.abs(joint)**2, axis=1)
        if not np.isclose(probability.sum(), 1., rtol=0., atol=1e-8):
            raise ArithmeticError("clock distribution is not normalized")
        signed = np.where(x < n//2, x, x-n)
        energy = center - PERIOD*signed/n
        return energy, probability / probability.sum()

    def qpe(self, trials, rng, bits=10, repeats=9, substeps=SUBSTEPS, center=None):
        """Median of an odd number of signed energy readings, with no postselection.

        Each run uses all 2**bits-1 base intervals. The readout-only inverse
        QFT omits swaps and uses two CNOTs per controlled phase.
        """
        trials, R = positive(trials), positive(repeats)
        if R % 2 == 0:
            raise ValueError("use an odd number of repetitions")
        grid, probability = self.clock(bits, substeps, center)
        samples = rng.choice(grid, size=(trials, R), p=probability)
        nsteps = substeps*(len(grid)-1)
        return dict(energy=np.median(samples, axis=1), shots=R, steps=R*nsteps,
                    max_steps=nsteps, qft_cnots=R*bits*(bits-1), grid=grid, prob=probability)

    def _zero_probabilities(self, dt, substeps=SUBSTEPS):
        """Classical simulator of P(0 at cycle j | all previous results zero).

        For each possible grid point propagate the unnormalized all-zero
        branch. Only binomial samples from this table are observed. Matrix
        squaring accelerates simulation, but the circuit still pays for
        every controlled step in the power.
        """
        energies = self.midpoint + np.arange(-_SCALE, _SCALE + 1) / _SCALE
        state = np.broadcast_to(self.model.REF, (len(energies), len(self.model.REF)))
        previous = np.ones(len(energies))
        power = np.linalg.matrix_power(self.model.step(dt), substeps)
        conditional = []
        for j in range(_GRIDS[-1][1]):
            phase = np.exp(1j * energies * dt * (substeps << j))
            state = (state + phase[:, None] * (state @ power.T)) / 2
            survival = np.sum(np.abs(state)**2, axis=1)
            probability = np.divide(survival, previous, out=np.zeros_like(previous),
                                    where=previous > 0)
            conditional.append(np.clip(probability, 0., 1.))
            previous = survival
            power = power @ power
        return np.array(conditional)

    def scan(self, trials, rng, dt=None, probes=8, record=False, substeps=SUBSTEPS):
        """Run independent energy searches in the prior window with a NumPy Generator.

        At each grid use 'probes' fresh preparations per valid candidate.
        Center the next grid on the best measured point and search one
        previous spacing to either side. The final grid winner is the readout.
        The prior must isolate the desired peak on the occupied branch.

        Each result is a length-trials array. 'shots' counts preparations,
        'cycles' counts actual ancilla measurements, 'accepted' counts all
        all-zero probes across the scan, 'steps' counts controlled step(dt)
        calls and 'time' is their total duration. 'max_steps' is the
        maximum within any one probe including its rejecting cycle. 'cnots'
        counts two-qubit gates before cross-step cancellations. There is no
        uncharged confirmation run or final state-preparation claim. With
        record=True the additional 'trace' list gives each grid of trial 0.
        """
        for name, n in (("trials", trials), ("probes", probes)):
            if not isinstance(n, (int, np.integer)) or n < 1:
                raise ValueError(f"{name} must be a positive integer")
        substeps = positive(substeps)
        if dt is None:
            dt = TAU/substeps
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        conditional = self._zero_probabilities(dt, substeps)
        centers = np.zeros(trials, dtype=int)
        shots, cycles, accepted, steps, longest = np.zeros((5, trials), dtype=np.int64)
        trace = []
        radius = _SCALE
        for spacing, m in _GRIDS:
            labels = centers[:, None] + np.arange(-radius, radius + 1, spacing)
            valid = np.abs(labels) <= _SCALE
            indices = np.where(valid, labels + _SCALE, 0)
            live = probes * valid
            shots += live.sum(axis=1)
            for j in range(m):
                # Each survivor pays for this cycle even if it now fails.
                measured = live.sum(axis=1)
                cycles += measured
                steps += (substeps << j) * measured
                longest = np.maximum(longest, (measured > 0) * (substeps * (2**(j+1) - 1)))
                live = rng.binomial(live, conditional[j, indices])
            accepted += live.sum(axis=1)
            # Random fractions break ties without overturning a one-count lead.
            scores = np.where(valid, live + rng.random(labels.shape), -1.)
            centers = labels[np.arange(trials), scores.argmax(axis=1)]
            if record:
                trace.append(dict(level=len(trace) + 1, cycles=m, probes=probes,
                                  energies=self.midpoint + labels[0, valid[0]] / _SCALE,
                                  counts=live[0, valid[0]], winner=self.midpoint + centers[0] / _SCALE))
            radius = spacing
        result = dict(energy=self.midpoint + centers / _SCALE, shots=shots, cycles=cycles,
                      accepted=accepted, steps=steps, time=dt * steps,
                      max_steps=longest, cnots=self.model.CONTROLLED_CNOT * steps
                      + getattr(self.model, "REF_CNOT", 0) * shots)
        if record:
            result["trace"] = trace
        return result


def run_experiment(spec, variational, trials=TRIALS, seed=SEED, readout=READOUT,
                   samples=128, quadrature_shots=4, bits=10, repeats=9,
                   schedule=None, probes=8, duration=5., slices=40, substeps=SUBSTEPS):
    """Generate one energy estimate per method and trial, without scoring.

    Each record exposes the preparation count, total controlled evolution
    time, total uncontrolled ramp time, CNOT total and largest single
    circuit CNOT count. Scan costs are realized totals with early exits.
    A trial is an entire experiment, including all optimization and scans.
    """
    model = spec.model
    if schedule is None:
        schedule = variational.TRAINING_SCHEDULE
    trials, readout = positive(trials), positive(readout)
    slices, substeps = positive(slices), positive(substeps)
    dt = TAU / substeps
    reference = getattr(model, "REF_CNOT", 0)
    # Measurement on some encodings requires entangling basis changes.
    # Charge their actual sum across three equally sampled settings, and
    # their largest individual cost to the largest circuit.
    bases = getattr(variational, "READOUT_CNOT", 0)
    largest_basis = getattr(variational, "MAX_READOUT_CNOT", 0)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("the ramp duration must be positive")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)]
    data = {}

    def controlled(name, result):
        overhead = result.get("qft_cnots", 0)
        result["cnots"] = model.CONTROLLED_CNOT * result["steps"] + overhead + reference * result["shots"]
        result["max_cnots"] = (model.CONTROLLED_CNOT * result["max_steps"]
                               + overhead // result["shots"] + reference)
        result["controlled_time"] = dt * result["steps"]
        result["ramp_time"] = 0.
        data[name] = result

    controlled("Fourier", spec.time_series(trials, streams[0], samples, quadrature_shots, substeps))
    controlled("QPE", spec.qpe(trials, streams[1], bits, repeats, substeps))
    controlled("Rodeo", spec.scan(trials, streams[2], dt, probes, record=True, substeps=substeps))

    def grouped(name, states, cost, rng, training=0, T=0.):
        # A statevector is reused to simulate identically prepared copies.
        # Each of their independent measurements is charged a full preparation.
        copies = np.broadcast_to(states, (trials, len(model.REF)))
        estimates = variational.measure(copies, readout, rng)
        shots = training + 3 * readout
        if shots % 3:
            raise ValueError("training and readout require equal batches in three settings")
        gates = shots * cost + (shots // 3) * bases
        data[name] = dict(energy=estimates, shots=shots, cnots=gates,
                          max_cnots=cost + largest_basis, controlled_time=0., ramp_time=shots * T,
                          states=states, training=training)

    ramp_cost = slices*model.RAMP_CNOT + getattr(model, "RAMP_SEED_CNOT", 0)
    grouped("Ramp", model.ramp(duration, slices), ramp_cost, streams[3], T=duration)
    seed_cost = getattr(model, "SEED_CNOT", 0)
    grouped("Growth", model.growth(duration, slices),
            slices*getattr(model, "GROWTH_CNOT", model.RAMP_CNOT) + seed_cost,
            streams[4], T=duration)
    states, training = variational.vqe(trials, streams[5], schedule=schedule)
    grouped("VQE", states, variational.CNOT_PER_ANSATZ, streams[6], training=training)
    return data


def wilson(hits, trials):
    """Pointwise two-sided 95% Wilson interval for a binomial proportion."""
    n = positive(trials)
    if not 0 <= hits <= n:
        raise ValueError("invalid hit count")
    z = 1.959963984540054
    p = hits/n
    a = z*z/n
    mid = (p + a/2)/(1 + a)
    half = z*np.sqrt(p*(1-p)/n + a/(4*n))/(1 + a)
    return (0. if hits == 0 else mid-half, 1. if hits == n else mid+half)


def hit_mask(energy, exact, tolerance=TOLERANCE):
    """Include decimal grid points on the boundary despite eigensolver roundoff."""
    margin = 32*np.finfo(float).eps*max(1., abs(exact))
    return np.abs(np.asarray(energy)-exact) <= tolerance + margin


def score(data, H, tolerance=TOLERANCE):
    """Only here is the exact ground energy introduced for scoring."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    exact = np.linalg.eigvalsh(H)[0]
    rows = []
    for name, record in data.items():
        error = record["energy"] - exact
        n = len(error)
        hits = int(np.count_nonzero(hit_mask(record["energy"], exact, tolerance)))
        lo, hi = wilson(hits, n)
        rows.append(dict(method=name, trials=n, hits=hits, success=hits/n,
                         low=lo, high=hi, bias=error.mean(),
                         mae=np.abs(error).mean(), rmse=np.sqrt(np.mean(error**2)),
                         p95=np.quantile(np.abs(error), 0.95),
                         shots=np.mean(record["shots"]),
                         controlled_time=np.mean(record["controlled_time"]),
                         ramp_time=np.mean(record["ramp_time"]),
                         cnots=np.mean(record["cnots"]),
                         max_cnots=np.max(record["max_cnots"])))
    return rows


def print_results(rows):
    print("Method     hits     95% interval      bias        MAE       RMSE   95% |err|")
    for r in rows:
        print("{method:8s} {hits:4d}   [{low:.4f},{high:.4f}]  {bias:+.6f}   "
              "{mae:.6f}   {rmse:.6f}   {p95:.6f}".format(**r))
    print("\nMethod    preparations  controlled t    ramp t      CNOT total  max in one run")
    for r in rows:
        print("{method:8s} {shots:13,.1f} {controlled_time:13,.1f} {ramp_time:10,.0f}"
              " {cnots:15,.0f} {max_cnots:15,d}".format(**r))


def write_csv(rows, path):
    with Path(path).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def median_hit_probability(grid, probability, exact, repeats=9, tolerance=TOLERANCE):
    """Score the *distribution* of an odd median, independently of Monte Carlo.

    The median misses low (high) exactly when a strict majority of readings
    miss low (high). These two events are disjoint. No trial is selected.
    """
    n = positive(repeats)
    if n % 2 == 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("use an odd sample and a finite nonnegative tolerance")
    grid, probability = np.asarray(grid), np.asarray(probability)
    if (grid.ndim != 1 or grid.shape != probability.shape or np.any(probability < 0)
            or not np.isclose(probability.sum(), 1.0)):
        raise ValueError("expected a normalized clock distribution")

    def tail(p):
        return sum(comb(n, j)*p**j*(1-p)**(n-j) for j in range(n//2+1, n+1))

    miss = ~hit_mask(grid, exact, tolerance)
    low = probability[miss & (grid < exact)].sum()
    high = probability[miss & (grid > exact)].sum()
    return float(np.clip(1-tail(low)-tail(high), 0., 1.))


def write_trials(data, path, H):
    """Save per-estimate results, including variable scan costs."""
    exact = np.linalg.eigvalsh(H)[0]
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        fields = ("energy", "shots", "controlled_time", "ramp_time", "cnots", "max_cnots")
        w.writerow(["method", "trial", *fields, "absolute_error", "hit"])
        for method, trial in data.items():
            columns = np.broadcast_arrays(*(trial[k] for k in fields))
            for i, row in enumerate(zip(*columns), 1):
                error = abs(row[0]-exact)
                w.writerow([method, i, *row, error, int(hit_mask(row[0], exact))])


def comparison_figure(rows):
    """Success intervals next to total and single-circuit entangling costs."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.1, 3.6),
                               gridspec_kw={"width_ratios": [1, 1.22]})
    ink, teal, red = "#18364c", "#00746f", "#ae421e"
    y = np.arange(len(rows))[::-1]
    names = [r["method"] for r in rows]
    a.axvline(TARGET, linestyle="--", lw=1.15, color=red)
    for i, r in zip(y, rows):
        p = r["success"]
        a.plot([r["low"], r["high"]], [i, i], color=teal, lw=1.7)
        a.scatter(p, i, color=teal, s=30, zorder=3)
        b.plot([r["max_cnots"], r["cnots"]], [i, i], lw=1.6, color="#92aab3")
    b.scatter([r["max_cnots"] for r in rows], y, s=34, marker="s",
              facecolors="white", edgecolors=ink, lw=1.4, zorder=3, label="Longest circuit")
    b.scatter([r["cnots"] for r in rows], y, s=32, color=teal, zorder=3, label="Mean total")
    left = min(.94, min(r["low"] for r in rows) - .007)
    a.set_xlim(max(-.01, left), 1.005)
    a.set_yticks(y, names)
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_xlabel("Fraction within 0.01 of the ground energy", fontsize=9)
    a.set_title("(a)   Success and 95% intervals", loc="left", color=ink, fontsize=11)
    b.set_xscale("log")
    b.set_yticks(y, [])
    b.set_xlim(6, max(2e9, 1.6 * max(r["cnots"] for r in rows)))
    b.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9])
    b.set_xlabel("CNOT gates per energy estimate", fontsize=9)
    b.set_title("(b)   Entangling gates", loc="left", color=ink, fontsize=11)
    b.legend(loc="lower center", bbox_to_anchor=(.5, -.015), ncol=2, fontsize=8.5,
             frameon=False, handletextpad=.25, columnspacing=1)
    for ax in (a, b):
        ax.set_ylim(-1.1, len(rows)-.35)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe3e7", lw=.6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#85979e")
        ax.tick_params(axis="y", length=0, colors=ink)
        ax.tick_params(axis="x", labelsize=9, colors=ink)
    fig.tight_layout(w_pad=2.)
    return fig
