"""Lipkin model, the common measured-energy task for Chapters 4–7. NumPy plus matplotlib.

Run python3 lipkin_comparison.py from this folder. In the course tree the
plot is saved in BookFigures/chapter7, in the portable lab beside this
file. The notebook and the printed tables use the defaults below.
"""
from pathlib import Path
import numpy as np
from lipkin_dynamics import H, REF, step, ramp, growth
import lipkin_dynamics as dynamics
import lipkin_vqe as variational
import energy_benchmark as bench
from energy_benchmark import (Spectroscopy, TRIALS, SEED, TOLERANCE, TARGET, READOUT, DT, TAU,
                              print_results, comparison_figure, wilson, write_csv,
                              median_hit_probability)

# Six off-diagonal magnitudes <= 1/3 and <0000|H|0000> = -4.
# The full spectrum lies in [-6,6]. No energy shift is required.
LOW, HIGH, CENTER = -6., -4., 0.
protocol = Spectroscopy(dynamics, midpoint=(LOW + HIGH)/2, center=CENTER)
time_series, time_states = protocol.time_series, protocol.time_states
clock, qpe, scan = protocol.clock, protocol.qpe, protocol.scan

TRAINING_SCHEDULE = variational.TRAINING_SCHEDULE


def run(trials=TRIALS, seed=SEED, readout=READOUT, samples=128,
        quadrature_shots=4, bits=10, repeats=9, schedule=TRAINING_SCHEDULE,
        probes=8, duration=5., slices=40):
    """Run complete trials including training, scans and readout."""
    return bench.run_experiment(protocol, variational, trials, seed, readout,
                                samples, quadrature_shots, bits, repeats, schedule,
                                probes, duration, slices)


def score(data, tolerance=TOLERANCE):
    return bench.score(data, H, tolerance)


def clock_sweep(bits, fractions, repeats=9):
    """Change the known phase origin by fractions of a bin. Validation only."""
    exact = np.linalg.eigvalsh(H)[0]
    spacing = bench.PERIOD / (2**bits)
    return np.array([median_hit_probability(*clock(bits, center=CENTER+x*spacing),
                                            exact, repeats) for x in fractions])


def transfer_figure(rows, pairing_rows):
    """Compare both six-method experiments and stress-test the Lipkin clock."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.35, 3.7))
    teal, ink, red = "#00766f", "#243f66", "#b74a18"
    y = np.arange(len(rows))[::-1]
    names = [r["method"] for r in rows]
    a.axvline(TARGET, ls="--", color=red, lw=1.1)
    for table, name, color, shift, marker in ((pairing_rows, "Pairing", ink, .16, "s"),
                                              (rows, "Lipkin", teal, -.16, "o")):
        by_name = {r["method"]: r for r in table}
        vals = [by_name[n] for n in names]
        a.hlines(y+shift, [r["low"] for r in vals], [r["high"] for r in vals],
                 color=color, lw=1.65)
        a.scatter([r["success"] for r in vals], y+shift, color=color, s=23,
                  marker=marker, label=name, zorder=3)
    a.set_yticks(y, names)
    lower = min(.945, min(r["low"] for r in rows+pairing_rows)-.005)
    a.set_xlim(lower, 1.005)
    a.set_ylim(-.6, 5.7)
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.set_title("(a)   Measured hit fractions", loc="left", fontsize=11)
    a.set_xlabel("1,000 trials per method", fontsize=10)
    a.grid(axis="x", color="#dce4e6", lw=.7)
    fractions = np.linspace(-.5, .5, 161)
    b.axhline(TARGET, ls="--", color=red, lw=1.1)
    for m, color in ((8, ink), (10, teal)):
        b.plot(fractions, clock_sweep(m, fractions), color=color, lw=2,
               label=f"{m} bits")
    b.set_title("(b)   Lipkin QPE, median of nine", loc="left", fontsize=11)
    b.set_xlabel("Shift of clock origin in bin widths", fontsize=10)
    b.set_xticks([-.5, -.25, 0, .25, .5])
    b.set_xlim(-.5, .5)
    b.set_ylim(-.032, 1.045)
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    b.set_ylabel("Hit probability", fontsize=10)
    b.grid(axis="y", color="#dce4e6", lw=.7)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.195), ncol=2,
                  frameon=False, fontsize=9, handlelength=1.5)
    fig.tight_layout(w_pad=1.5)
    return fig


def write_trials(data, path):
    """Save all individual Lipkin estimates."""
    bench.write_trials(data, path, H)


def main():
    import matplotlib.pyplot as plt
    data = run()
    rows = score(data)
    print(f"{TRIALS} trials, seed {SEED}, tolerance {TOLERANCE}")
    print_results(rows)
    print(f"\nMean number of measured rodeo cycles: {data['Rodeo']['cycles'].mean():.2f}")
    folder = Path(__file__).resolve().parent
    book = folder.parent.parent / "BookFigures" / "chapter7"
    target = book if folder.parent.name == "BookPrograms" and book.is_dir() else folder
    import pairing_comparison as pair
    pair_rows = pair.score(pair.run())
    fig = transfer_figure(rows, pair_rows)
    for fmt in ("png", "pdf"):
        fig.savefig(target / ("lipkin_comparison." + fmt), dpi=185, bbox_inches="tight")
    plt.close(fig)
    if target == folder:
        write_csv(rows, folder / "lipkin_results.csv")
        write_trials(data, folder / "lipkin_trials.csv")
        write_csv(pair_rows, folder / "pairing_results.csv")


if __name__ == "__main__":
    main()
