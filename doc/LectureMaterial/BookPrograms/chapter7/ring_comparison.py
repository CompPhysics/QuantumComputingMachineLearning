"""Six measured energy estimates on four-site Heisenberg and Hubbard rings.

Run python3 ring_comparison.py for the chapter or add --output DIR for
the CSV tables, individual estimates and plots. NumPy simulates the
circuits. Only the validation and scoring routines need the spectrum.
"""
from pathlib import Path
import numpy as np

import energy_benchmark as bench
import heisenberg_model as spin
import hubbard_model as charge
import hubbard_vqe

MODELS = {"Heisenberg": spin, "Hubbard": charge}
VQE = {"Heisenberg": spin, "Hubbard": hubbard_vqe}
# Both populated spectral branches have a unique low peak in [-3,-1].
# Use different signed phase branches, both of width 14.
PROTOCOLS = {"Heisenberg": bench.Spectroscopy(spin, midpoint=-2., center=0.),
             "Hubbard": bench.Spectroscopy(charge, midpoint=-2., center=4.)}
FOLLOW_UP = {
    "Heisenberg": dict(duration=20., slices=160, repeats=25),
    "Hubbard": dict(duration=20., slices=160, substeps=16, readout=800_000),
}


def run(name, follow_up=False, **overrides):
    """Generate all estimates. Override trials, seed or any protocol budget.

    The follow-up reruns every row with a new seed. The changes to time
    and slice count apply to both paths. On Hubbard, substeps affects
    all spectroscopy methods and readout affects all three direct methods.
    """
    if name not in MODELS:
        raise ValueError("name must be Heisenberg or Hubbard")
    settings = dict(seed=bench.SEED)
    if follow_up:
        settings.update(FOLLOW_UP[name], seed=bench.SEED+1)
    settings.update(overrides)
    return bench.run_experiment(PROTOCOLS[name], VQE[name], **settings)


def score(name, data, tolerance=bench.TOLERANCE):
    return bench.score(data, MODELS[name].H, tolerance)


def summary(name, follow_up, rows):
    """Label rows with the settings and retain full numerical precision."""
    label = "follow-up" if follow_up else "original"
    return [dict(model=name, budget=label, seed=bench.SEED+int(follow_up), **r) for r in rows]


def previous_rows():
    """Repeat the two earlier calculations for the four-model comparison."""
    import pairing_comparison as pair
    import lipkin_comparison as lipkin
    return {name: module.score(module.run()) for name, module in
            (("Pairing", pair), ("Lipkin", lipkin))}


def validate_state(name, states):
    """Energy excess and infidelity before readout. Accept a state or rows."""
    H = MODELS[name].H
    eig, vec = np.linalg.eigh(H)
    x = np.asarray(states)
    mean = np.sum(x.conj() * (x @ H.T), axis=-1).real
    return mean-eig[0], 1-abs(x @ vec[:, 0].conj())**2


def digital_check(name, substeps):
    """Post hoc check on the branch used by the signed phase register."""
    protocol = PROTOCOLS[name]
    m = bench.positive(substeps)
    U = np.linalg.matrix_power(protocol.model.step(bench.TAU/m), m)
    phases = np.linalg.eigvals(U)*np.exp(1j*protocol.center*bench.TAU)
    return (protocol.center - np.angle(phases)/bench.TAU).min()


def path_figure():
    """Separate finite-time preparation error from measurement noise."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.55), sharey=True)
    times = np.arange(2., 24.5, .5)
    for ax, (name, model) in zip(axes, MODELS.items()):
        ax.axhline(bench.TOLERANCE, color="#a44419", ls="--", lw=1.25)
        for method, prepare, color, marker in (
                ("Ramp", model.ramp, "#233e67", "o"),
                ("Growth", model.growth, "#00776a", "s")):
            states = np.stack([prepare(t, round(8*t)) for t in times])
            errors, _ = validate_state(name, states)
            ax.semilogy(times, errors, label=method, color=color, lw=2,
                        marker=marker, markevery=[6, 36], markersize=5.5)
        ax.set_title(name, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel(r"Duration $T$  ($\Delta t=1/8$)", fontsize=10)
        ax.set_xticks([2, 5, 10, 15, 20, 24])
        ax.set_xlim(1.7, 24.4)
        ax.grid(axis="y", color="#dfe5e7", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"Energy excess  $\langle H\rangle-E_0$", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles+[axes[0].lines[0]], labels+["Tolerance 0.01"],
               loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(rect=[0, .095, 1, 1])
    return fig


def hit_figure(original, follow_up):
    """Empirical success for all four models. Color indicates a threshold only."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    ink = "#1a3954"
    ax.set(xlim=(-1.29, 6.12), ylim=(-.77, 7.32))
    ax.axis("off")
    names = ["Pairing", "Lipkin", "Heisenberg", "Hubbard"]
    columns = [original[k] for k in names] + [follow_up[k] for k in names[2:]]
    for x, title in ((2, "Original settings"), (5.1, "Follow-up")):
        ax.text(x, 7, title, ha="center", va="center", fontsize=11, weight="bold", color=ink)
    methods = [r["method"] for r in columns[0]]
    for j, method in enumerate(methods):
        ax.text(-.08, 5.5-j, method, ha="right", va="center", fontsize=10, color=ink)
    for i, (name, rows) in enumerate(zip(names+names[2:], columns)):
        x = i + (.1 if i >= 4 else 0)
        ax.text(x+.5, 6.34, name, fontsize=9.5, color=ink, ha="center", va="center")
        for j, row in enumerate(rows):
            assert row["method"] == methods[j]
            passed = row["success"] >= bench.TARGET
            fill, color = ("#daefea", "#005e55") if passed else ("#fce4d4", "#8c310c")
            ax.add_patch(Rectangle((x+.012, 5.025-j), .976, .95, fc=fill))
            ax.text(x+.5, 5.5-j, f"{row['success']:.1%}", color=color,
                    ha="center", va="center", weight="bold" if not passed else "normal")
    ax.text(0, -.44, "Absolute error ≤ 0.01    ·    1,000 trials per cell    ·    Bold values fall below 95%",
            fontsize=9.3, color=ink, va="center")
    fig.tight_layout(pad=.25)
    return fig


def main(output=None):
    """Reproduce tables and illustrations in the tree or a portable copy."""
    import matplotlib.pyplot as plt
    here = Path(__file__).resolve().parent
    in_book = here.parent.name == "BookPrograms" and (here.parents[1]/"BookFigures").is_dir()
    folder = Path(output) if output else (here.parents[1]/"BookFigures/chapter7" if in_book else here)
    folder.mkdir(parents=True, exist_ok=True)
    save_data = bool(output) or not in_book
    original, follow_up = previous_rows(), {}
    together = [row for name, rows in original.items() for row in summary(name, False, rows)]
    for name, model in MODELS.items():
        for updated, table in ((False, original), (True, follow_up)):
            data = run(name, updated)
            table[name] = rows = score(name, data)
            labeled = summary(name, updated, rows)
            together.extend(labeled)
            label = labeled[0]["budget"]
            print(f"\n{name}, {label}, seed {labeled[0]['seed']}, E0 = {np.linalg.eigvalsh(model.H)[0]:.9f}")
            bench.print_results(rows)
            if save_data:
                stem = name.lower()+"_"+label.replace("-", "")
                bench.write_csv(labeled, folder / (stem+"_results.csv"))
                bench.write_trials(data, folder / (stem+"_trials.csv"), model.H)
    if save_data:
        bench.write_csv(together, folder / "four_model_results.csv")
    for filename, fig in (("ring_paths", path_figure()),
                          ("four_model_hits", hit_figure(original, follow_up))):
        for ext in (".pdf", ".png"):
            fig.savefig(folder / (filename+ext), dpi=185, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    # The chapter notebook uses runpy and inherits the kernel's arguments.
    if __package__ is None:  # direct script, unlike runpy.run_path
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, help="write CSVs and figures here")
        main(parser.parse_args().output)
    else:
        main()
