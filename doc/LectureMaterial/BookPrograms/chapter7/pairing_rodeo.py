"""Finite-shot rodeo spectroscopy for the common two-pair benchmark.

Each probe starts in REF and tests a candidate energy with one recycled
ancilla. A one rejects that probe immediately. The energy estimate uses
only the surviving counts, including ties resolved uniformly at random.
No eigenvalue, eigenvector, or exact acceptance rate enters the search.

The cycle times are dyadic, not Gaussian. With tau = 8 dt the passband
of m zeros is the uniform-clock phase-estimation kernel centered on the
candidate, repeated with period 2 pi / tau = 14 at the default step.
The experiment measures a separate yes/no outcome for each candidate.
All unsuccessful probes, and all four grids, cost resources.
"""

import numpy as np

if __package__:
    from .pairing_spectra import DT, protocol
else:
    from pairing_spectra import DT, protocol

_zero_probabilities = protocol._zero_probabilities
scan = protocol.scan


if __name__ == "__main__":
    from pairing_dynamics import H
    results = scan(1000, np.random.default_rng(8))
    # Diagonalization is used only to score the completed experiment.
    reference = np.linalg.eigvalsh(H)[0]
    error = results["energy"] - reference
    print("Fraction within 0.01:", np.mean(np.abs(error) <= 0.01))
    print("Energy RMSE:", np.sqrt(np.mean(error**2)))
    for name, values in results.items():
        print(f"Mean {name}: {values.mean():.6g}")
