"""Section 6.7.4. Run the matched comparisons, plot them and optionally export CSV."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mps_vqe import CAPS, TARGET, Correction, classical, diagnostics, fit, lipkin_bound, trial
from pauli_circuits import gate_counts
from qft import positive_int
from vqe_readout import Readout
from bookplot import plt, savefig

SHOTS = 4096                       # per setting
INPUTS = ("product", "MPS")
COLORS = ("#145D96", "#AF4418", "#17816A")
prepared = lru_cache(None)(trial)  # reuse fixed gates, always charge their execution


def paired_inputs(name):
    for label, chi in zip(INPUTS, (None, CAPS[name])):
        yield label, prepared(name, chi)


def comparison():
    """Main experiment. Independent DMRG baselines, two VQE runs and their histories."""
    dmrg, runs, histories = [], [], []
    for name, cap in CAPS.items():
        low = classical(name, cap)
        high = classical(name, 2*cap)
        dmrg.extend([low, high])
        for label, tr in paired_inputs(name):
            ans = Correction(tr)
            result = fit(ans)
            stats = diagnostics(name, result.psi)
            assert abs(stats["energy"]-result.history[-1]["energy"]) < 1.e-10
            if tr.chi:
                assert abs(low["energy"]-tr.energy) < 1.e-10
            circuit = ans.circuit(result.theta)
            v = circuit.run().psi.reshape(len(result.psi), -1)
            assert np.linalg.norm(v[:, 1:]) < 1.e-10
            assert abs(abs(np.vdot(v[:, 0], result.psi))-1) < 1.e-10
            _, cnots, depth = gate_counts(circuit)
            key = dict(model=name, start=label)
            first = None
            for step in result.history:
                error = step["energy"]-tr.E0
                histories.append(dict(**key, **step, error=error))
                if first is None and error <= TARGET:
                    first = step["at_value"]
            readout = Readout(tr.H)
            groups = len(readout.groups)
            samples = readout.sample(result.psi, SHOTS, np.random.default_rng(840+len(runs)),
                                     repeats=1000)
            runs.append(dict(**key, E0=tr.E0, initial_error=tr.energy-tr.E0, **stats,
                             params=ans.n_params, iterations=result.iterations,
                             evaluations=result.evaluations, first_hit=first, stop=result.stop,
                             sweeps=tr.sweeps, work=tr.work, prep_cnot=tr.cnots, cnot=cnots,
                             depth=depth, groups=groups, shots_per_group=SHOTS,
                             predicted_se=np.sqrt(readout.variances(result.psi).sum()/SHOTS),
                             empirical_se=samples.std(ddof=1), budget=readout.budget(result.psi, TARGET)))
    return dmrg, runs, histories


def sensitivity(name, seeds=range(8), layers=(1, 2), spread=.1):
    """Match each starting angle vector across inputs. Include zero as a separate control."""
    seeds = tuple(seeds)
    for depth in layers:
        for label, tr in paired_inputs(name):
            ans = Correction(tr, layers=depth)
            for seed in (None,) + seeds:
                x = None if seed is None else np.random.default_rng(seed).normal(0., spread, ans.n_params)
                result = fit(ans, theta0=x, maxiter=120)
                yield dict(model=name, start=label, layers=depth, seed=seed,
                           iterations=result.iterations, evaluations=result.evaluations,
                           stop=result.stop, grad_norm=result.history[-1]["grad_norm"],
                           error=result.history[-1]["energy"]-tr.E0)


def lipkin_test():
    """A variational lower bound and a minimal change of the rotation set."""
    for label, tr in paired_inputs("lipkin"):
        bound = lipkin_bound(tr)
        base = fit(Correction(tr))
        ans = Correction(tr, extended=True)
        extra = fit(ans)
        _, cnots, depth = gate_counts(ans.circuit(extra.theta))
        yield dict(start=label, invariant=bound["invariant"], multiplier=bound["multiplier"],
                   floor=bound["error"], original_error=base.history[-1]["energy"]-tr.E0,
                   extended_error=extra.history[-1]["energy"]-tr.E0, iterations=extra.iterations,
                   evaluations=extra.evaluations, cnot=cnots, depth=depth)


def sampled_fit(ans, seed, steps=30, shots=SHOTS, gain=.03):
    """Fixed-budget SPSA. Two measured energies per step, then a fresh final estimate.

    The two starts share random directions. Independent streams generate the
    measurement counts. No exact energy, gradient or post-selection in the loop.
    """
    steps = positive_int(steps, "steps")
    shots = positive_int(shots, "shots")
    rng = np.random.default_rng([seed, 1])
    counts = np.random.default_rng([seed, 2, int(ans.tr.chi is not None)])
    readout = Readout(ans.tr.H)

    def measure(x):
        return readout.sample(ans.state(x), shots, counts)[0]

    theta = np.zeros(ans.n_params)
    for k in range(steps):
        direction = rng.choice([-1., 1.], size=ans.n_params)
        c = .10/(1+k)**.101
        a = gain/(1+k/10)**.602
        diff = measure(theta+c*direction) - measure(theta-c*direction)
        theta -= a*direction*diff/(2*c)
    final = measure(theta)
    # All quantities involving exact state vectors below are validation data.
    psi = ans.state(theta)
    stats = diagnostics(ans.tr.name, psi)
    return dict(model=ans.tr.name, start=INPUTS[int(ans.tr.chi is not None)], seed=seed,
                steps=steps, shots_per_group=shots, preparations=(2*steps+1)*shots*len(readout.groups),
                estimate=final, predicted_se=np.sqrt(readout.variances(psi).sum()/shots), **stats)


def convergence(dmrg, histories):
    """Compare every accepted iterate against both the target and the low-cap MPS."""
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), sharey=True)
    for ax, name in zip(axes.flat, CAPS):
        for label, color, marker in zip(INPUTS, COLORS, ("o", "s")):
            rows = [r for r in histories if r["model"] == name and r["start"] == label]
            ax.semilogy([r["at_value"] for r in rows],
                        [max(1.e-6, r["error"]) for r in rows],
                        color=color, lw=1.65, marker=marker, ms=3.7, label=label+" + VQE")
        low = next(r for r in dmrg if r["model"] == name)
        ax.axhline(low["error"], color=COLORS[2], ls="--", lw=1.4, label="DMRG alone")
        ax.axhline(TARGET, color="#41464D", ls=":", label="Target")
        ax.set_title(name.title(), loc="left", fontsize=12)
        ax.set_ylim(5.e-7, 5.)
        ax.set_yticks([1., 1.e-2, 1.e-4, 1.e-6])
        ax.grid(alpha=.18)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$E-E_0$")
    for ax in axes[1]:
        ax.set_xlabel("Energy evaluations")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .925))
    return fig


def correlations(dmrg, runs):
    """Entropy is not a surrogate for overlap."""
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.6))
    x = np.arange(len(CAPS))
    low, high = dmrg[::2], dmrg[1::2]
    labels = ("DMRG alone", "product + VQE", "MPS + VQE")
    for ax, field, title in zip(axes, ("entropy", "overlap"),
                                ("Central entropy (bits)", "Ground-state weight")):
        for k, rows in enumerate((low, runs[::2], runs[1::2])):
            ax.bar(x+(k-1)*.24, [r[field] for r in rows], .22, label=labels[k],
                   color=COLORS[(k+2)%3])
        ax.hlines([r[field] for r in high], x-.39, x+.39, color="#232325", lw=1.8, label="Exact")
        ax.set_xticks(x)
        ax.set_xticklabels(["Lipkin", "Pairing", "Heis.", "Hubbard"], fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .89))
    return fig


def main(output=None):
    dmrg, runs, histories = comparison()
    savefig(convergence(dmrg, histories), 6, "mps_vqe_convergence")
    savefig(correlations(dmrg, runs), 6, "mps_vqe_correlations")
    scan = [r for name in CAPS for r in sensitivity(name, layers=range(1, 4 if name == "hubbard" else 3))]
    noisy = [sampled_fit(Correction(tr), seed) for name in CAPS
             for _, tr in paired_inputs(name) for seed in range(8)]
    bounds = list(lipkin_test())
    print("Model       start    dE(initial)  dE(final)       w0   I   N_E  CNOT depth")
    for r in runs:
        print("{model:11s} {start:7s} {initial_error:11.6f} {error:10.6f} {overlap:8.5f} "
              "{iterations:3d} {evaluations:5d} {cnot:5d} {depth:5d}".format(**r))
    for r in bounds:
        print("Lipkin {start}: floor {floor:.8f}, extended {extended_error:.3g}".format(**r))
    for name in CAPS:
        for label in INPUTS:
            sub = [r for r in scan if r["model"] == name and r["start"] == label]
            for depth in sorted({r["layers"] for r in sub}):
                zero, *rest = [r for r in sub if r["layers"] == depth]
                print(name, label, depth, "zero %.5g median %.5g hits %d/8 limit %d" % (
                    zero["error"], np.median([r["error"] for r in rest]),
                    sum(r["error"] <= TARGET for r in rest), sum(r["stop"] == "limit" for r in rest)))
            shots = [r for r in noisy if r["model"] == name and r["start"] == label]
            print(name, label, "SPSA", shots[0]["preparations"], np.median([r["error"] for r in shots]))
    tables = dict(dmrg=dmrg, runs=runs, history=histories, starts=scan, lipkin=bounds, spsa=noisy)
    if output is not None:
        root = Path(output)
        root.mkdir(exist_ok=True, parents=True)
        for name, data in tables.items():
            with (root / ("mps_vqe_"+name+".csv")).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="directory for all six data tables")
    # The chapter notebook executes this file via runpy in a live kernel.
    shell = sys.modules.get("IPython")
    embedded = shell is not None and shell.get_ipython() is not None
    main(parser.parse_args([] if embedded else None).csv)
