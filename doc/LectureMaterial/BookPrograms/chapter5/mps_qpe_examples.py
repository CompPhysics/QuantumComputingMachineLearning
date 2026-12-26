"""Reproduce the two figures and numerical examples of Section 5.6.4.

Run directly for a report, or import and call main("results") to save CSVs.
"""
import csv
from pathlib import Path

import numpy as np

from mps_qpe import CAPS, analyse, clock, cost, heisenberg_step, trial, spectrum
from mps_preparation import inverse_probability
from bookplot import plt, savefig

INK, TEAL, RUST = "#183959", "#00796f", "#b34d25"


def trials():
    """One direct reference plus independent sweeps at each cap."""
    return [trial(name, cap) for name, caps in CAPS.items() for cap in (None, *caps)]


def _axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dddddd", linewidth=.6)


def plot_overlaps(rows):
    """The horizontal coordinates are categorical. Join successive DMRG caps only."""
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), sharey=True)
    for ax, name in zip(axes.flat, CAPS):
        part = [a for a in rows if a["model"] == name]
        x = np.arange(len(part))
        for key, color, mark, ls, label in (
                ("overlap", INK, "o", "-", r"Input ground weight $w_0$"),
                ("probability", RUST, "s", "--", r"Nearest-bin probability $p$")):
            y = [a[key] for a in part]
            ax.plot(x[1:], y[1:], marker=mark, ls=ls, lw=1.65, color=color, ms=5,
                    label=label, markerfacecolor="white")
            ax.plot(0, y[0], marker=mark, color=color, ms=5, markerfacecolor="white")
        ax.axvline(.5, color="#aaaaaa", ls=":", lw=.9)
        ax.set_xticks(x, [str(a["chi"]) for a in part])
        ax.set_title(name.capitalize(), fontsize=11)
        ax.set_ylim(-.025, 1.065)
        ax.set_xlim(-.3, len(part)-.7)
        _axes(ax)
    for ax in axes[1]:
        ax.set_xlabel(r"Reference or bond cap $\chi$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=.07, right=.98, bottom=.1, top=.85, hspace=.33, wspace=.13)
    return fig


def plot_hubbard(tr):
    """Ground and excited contributions in the same physical energy interval."""
    if tr.name != "hubbard":
        raise ValueError("Use a Hubbard input")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.65), sharey=True)
    for m, ax in zip((4, 8), axes):
        grid, p, joint = clock(tr, m)
        a = analyse(tr, m)
        show = (grid >= -5.5) & (grid <= 5.5)
        width = .88*a["spacing"]
        ax.bar(grid[show], joint[show], color=TEAL, width=width,
               label="Ground contribution")
        ax.bar(grid[show], (p-joint)[show], bottom=joint[show], width=width,
               color="#dc905d", label="Excited contributions")
        ax.axvline(tr.E0, ls="--", lw=1.2, color=INK, label=r"Exact $E_0$")
        ax.set_title(fr"$m={m}$     $p={a['probability']:.3f}$     $F={a['fidelity']:.3f}$",
                     fontsize=10)
        ax.set_xlim(-5.8, 5.8)
        ax.set_ylim(0, .65)
        ax.set_xlabel("Decoded energy")
        _axes(ax)
    axes[0].set_ylabel("Probability per bin")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.08, right=.985, bottom=.17, top=.77, wspace=.10)
    return fig


def plot_cost(rows):
    """Expected cost divided by the cost of repeating the direct reference."""
    fig, ax = plt.subplots(figsize=(7.7, 3.8), layout="constrained")
    values = np.geomspace(1.e2, 1.e5, 201)
    ref = next(a for a in rows if a["chi"] == "ref")
    for a in rows:
        if a["chi"] == 1:
            continue
        ratios = [cost(a, b)/cost(ref, b) for b in values]
        label = "Reference" if a is ref else fr"$\chi={a['chi']}$"
        ax.plot(values, ratios, lw=1.75, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("CNOTs per phase-estimation circuit, excluding preparation")
    ax.set_ylabel("Expected cost / reference")
    ax.legend(ncol=2, frameon=False)
    _axes(ax)
    return fig


def main(output=None):
    inputs = trials()
    rows = [analyse(tr) for tr in inputs]
    print("Eight control qubits. Exact evolution. All energies refer to the selected sector.")
    print("model         cap   E(trial)     w0       p       F    mean   R95  work  prep CNOT")
    for a in rows:
        print(f"{a['model']:12} {str(a['chi']):>4} {a['energy']:10.6f} {a['overlap']:7.4f}"
              f" {a['probability']:7.4f} {a['fidelity']:7.4f} {a['mean_runs']:7.3f}"
              f" {a['runs95']:3} {a['work']:5} {a['prep_cnot']:7}")
        assert abs(a["joint"]-a["probability"]*a["fidelity"]) < 1.e-12
        assert 1-a["overlap"] <= (a["energy"]-a["E0"])/a["gap"] + 1.e-10
        if a["chi"] == max(CAPS[a["model"]]):
            assert abs(1-a["overlap"]) < 1.e-10

    loader = trial("hubbard", 8)
    _, states = spectrum("hubbard")
    print("Inverse circuit, all-zero probability on trial and exact states:",
          *(f"{inverse_probability(loader.circuit, x):.6f}"
            for x in (loader.psi, states[:, 0])))
    scan = [analyse(tr, m, tol) for tr in inputs for m in range(4, 12)
            for tol in (None, .1)]
    print("Hubbard reference and cap 8. Single nearest bin.")
    print("cap    m   bin    decoded      p      joint      F")
    for a in scan:
        if (a["model"] == "hubbard" and a["chi"] in ("ref", 8)
                and a["m"] in (4, 6, 8) and a["tolerance"] == "nearest"):
            print(f"{str(a['chi']):>3} {a['m']:4} {a['bin']:4} {a['bin_energy']:10.6f}"
                  f" {a['probability']:8.5f} {a['joint']:8.5f} {a['fidelity']:8.5f}")

    budget = []
    for B in (100, 1000, 10000, 20000, 100000):
        for name in CAPS:
            subset = [a for a in rows if a["model"] == name]
            best = min(subset, key=lambda a: cost(a, B))
            if name == "hubbard":
                print(f"Hubbard, clock cost {B:6}, least mean CNOTs per accepted reading"
                      f" {cost(best,B):9.1f} at {best['chi']}")
            for a in subset:
                budget.append(dict(model=name, chi=a["chi"], clock_cnot=B,
                                   prep_cnot=a["prep_cnot"], probability=a["probability"],
                                   fidelity=a["fidelity"], expected_cnot=cost(a, B)))

    approx = [heisenberg_step(tr, r) for tr in inputs if tr.name == "heisenberg"
              and tr.chi != 1 for r in (1, 2, 4, 8, 16, 32)]
    print("Heisenberg, cap 4. First-order steps in one controlled base unitary.")
    print(" r   mode    p(k=77)    F(k=77)   clock CNOTs  expected CNOTs")
    for a in approx:
        if a["chi"] == 4:
            print(f"{a['r']:2} {a['mode']:6} {a['probability']:11.6f} {a['fidelity']:11.6f}"
                  f" {a['clock_cnot']:12} {a['expected_cnot']:15.1f}")
            assert a["clock_cnot"] == 48*a["r"]*255 + 68

    savefig(plot_overlaps(rows), 5, "mps_qpe_overlap")
    hub = next(t for t in inputs if t.name == "hubbard" and t.chi is None)
    savefig(plot_hubbard(hub), 5, "mps_qpe_clock")
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        for key, table in (("inputs", rows), ("clocks", scan),
                           ("costs", budget), ("trotter", approx)):
            with (folder/f"mps_qpe_{key}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()
