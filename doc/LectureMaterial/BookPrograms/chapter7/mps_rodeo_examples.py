"""Section 7.7.8. Reproduce the figures and export six data tables."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mps_rodeo import (MODELS, SEED_CAPS, TARGET, Paths, comparison, first_hit,
                        history, hubbard_scan, path_scan, sample_checks, summary)
from bookplot import plt, savefig

MAIN = ("product", "MPS", "seed", "refine", "grow")
ROUTES = ("product", "MPS", "refine", "grow")
LABELS = ("Product", "Full MPS", "Refinement", "Growth")
COLORS = ("#354B68", "#BB4B15", "#764CA0", "#007864")


def plot_convergence(histories):
    """A crossing at the left edge means that filtering is unnecessary."""
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 5.6), sharey=True)
    for ax, name in zip(axes.flat, MODELS):
        stop = 84 if name == "hubbard" else 17
        for route, label, color, style in zip(ROUTES, LABELS, COLORS, ("-", "--", "-.", "-")):
            rows = histories[name, route][:stop+1]
            x = [r["cycles"] for r in rows]
            y = [1-r["fidelity"] for r in rows]
            ax.semilogy(x, y, ls=style, color=color, lw=1.9, label=label)
            hit = first_hit(rows)
            if hit:
                ax.plot(hit["cycles"], 1-hit["fidelity"], "o", color=color,
                        markersize=5, markeredgecolor="white", markeredgewidth=.6, zorder=5)
        ax.axhline(1-TARGET, color="#555555", ls=":", lw=1.35, label="Target")
        ax.set_xlim(-stop*.035, stop)
        ax.set_ylim(1.e-6, 1.)
        ax.set_title(name.title(), loc="left", fontsize=12)
        ax.set_xticks(range(0, stop+1, 20 if stop > 20 else 4))
        ax.grid(alpha=.2)
        ax.set_xlabel("Successful cycles in sequence")
    for ax in axes[:, 0]:
        ax.set_ylabel("Conditional infidelity")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    return fig


def plot_hubbard(rows):
    """Separate errors in the propagator from errors in the resonance."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.7))
    for r, color, ls in zip((0, 1, 2, 4), COLORS, ("-", "--", "-.", ":")):
        data = [x for x in rows if x["route"] == "MPS" and x["r"] == r
                and x["center"] == "ground" and x["cycles"] <= 24]
        left.semilogy([x["cycles"] for x in data], [1-x["fidelity"] for x in data],
                      color=color, ls=ls, lw=2, label=f"r = {r}" if r else "Exact")
    left.axhline(1-TARGET, color="#606060", lw=1.1, ls=":")
    left.set(title="Ground energy as setting", ylabel="Conditional infidelity",
             xlim=(0, 24), ylim=(1.e-7, .4))
    left.legend(frameon=False, ncol=2, loc="upper right")
    for route, color in zip(("product", "MPS"), COLORS):
        data = [x for x in rows if x["route"] == route and x["center"] == "DMRG"
                and x["cycles"] <= 30]
        for field, tag, ls in (("fidelity", "F", "-"), ("acceptance", "P", "--")):
            right.plot([x["cycles"] for x in data], [x[field] for x in data],
                       label=f"{route}, {tag}", color=color, lw=1.9, ls=ls)
    right.set(title="DMRG energy as setting", ylabel="Probability", xlim=(0, 30), ylim=(-.03, 1.03))
    right.legend(frameon=True, fontsize=8, ncol=2, loc="center right")
    for ax in (left, right):
        ax.set_xlabel("Successful cycles in sequence")
        ax.grid(alpha=.2)
    fig.tight_layout()
    return fig


def time_costs(times=(1, 2, 5, 10, 20, 40)):
    """Compare a fixed choice of duration with a small predeclared scan."""
    for name in MODELS:
        paths = Paths(name)
        for route in ("refine", "grow"):
            for T in times:
                x = paths.evolve(route, T, 8*T)
                yield dict(T=T, slices=8*T, **summary(x, history(x)))


def main(output=None):
    results, histories = comparison()
    print("Model       input       initial     prep    M    accept    calls    CNOTs/output")
    for row in results:
        if row["route"] in MAIN or row["route"] in ("even", "double"):
            print("{model:11} {route:9} {initial_weight:9.6f} {prep:8} {cycles:4} "
                  "{acceptance:9.5f} {calls:8.3f} {cnot:12.1f}".format(**row))
    trace = [dict(model=name, route=route, **row)
             for (name, route), data in histories.items() for row in data]
    hub = list(hubbard_scan())
    savefig(plot_convergence(histories), 7, "mps_rodeo_convergence")
    savefig(plot_hubbard(hub), 7, "mps_rodeo_hubbard")
    exp = list(sample_checks())
    times = list(time_costs())
    for name in MODELS:
        runs = [r for r in times if r["model"] == name and r["route"] == "grow" and r["reached"]]
        if runs:
            best = min(runs, key=lambda r: r["cnot"])
            print("Growth scan {model}, T={T}, M={cycles}, cost={cnot:.1f}".format(**best))
    data = dict(results=results, history=trace, paths=list(path_scan()),
                times=times, hubbard=hub, sampled=exp)
    if output is not None:
        dest = Path(output)
        dest.mkdir(exist_ok=True, parents=True)
        for name, rows in data.items():
            with (dest / f"mps_rodeo_{name}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="directory for the six numerical tables")
    shell = sys.modules.get("IPython")
    embedded = shell is not None and shell.get_ipython() is not None
    main(parser.parse_args([] if embedded else None).csv)
