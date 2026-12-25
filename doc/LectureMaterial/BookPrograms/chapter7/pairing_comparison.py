"""A common measured-energy task for Chapters 4–7. NumPy plus matplotlib.

Run python3 pairing_comparison.py from this folder. In the course tree the
plot is saved in BookFigures/chapter7, in the portable lab beside this
file. The notebook and the printed tables use the defaults below.
"""
from pathlib import Path
import numpy as np
import pairing_vqe as variational
from pairing_dynamics import H, REF, ramp, growth, CONTROLLED_CNOT, RAMP_CNOT
from pairing_spectra import protocol, time_series, qpe, positive
from pairing_rodeo import scan
from pairing_vqe import vqe, measure, CNOT_PER_ANSATZ

import energy_benchmark as bench
from energy_benchmark import (TRIALS, SEED, TOLERANCE, TARGET, READOUT, DT, TAU,
                              print_results, comparison_figure, wilson, write_csv)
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
    fig = comparison_figure(rows)
    for fmt in ("png", "pdf"):
        fig.savefig(target / ("pairing_comparison." + fmt), dpi=185, bbox_inches="tight")
    plt.close(fig)
    if target == folder:
        write_csv(rows, folder / "pairing_results.csv")


if __name__ == "__main__":
    main()
