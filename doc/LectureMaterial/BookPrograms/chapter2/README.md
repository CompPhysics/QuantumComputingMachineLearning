# Programs for Chapter 2

Synchronized with `chapter2.tex` (reviewed version of 8 November 2026). These programs reproduce the chapter's numerical tables and plots and check the revised finite-dimensional examples. General complexity and approximation claims are explained in the text rather than proved by these numerical checks.

Qubit 0 is the leftmost tensor factor and the most significant bit. Run a program directly, for example:

```sh
python BookPrograms/chapter2/two_level_system.py
```

NumPy and Matplotlib are the only numerical/plotting dependencies. The common modules in `../common/` are unchanged. Generated figures go to `../../BookFigures/chapter2/` as PDF and PNG.

| Program | Examples and checks |
|---|---|
| `dirac_algebra.py` | Inner/outer products, projectors, Pauli algebra, tensor products, spectral decomposition, and a matrix-exponential power series without factorial-induced object arrays. |
| `bloch_sphere.py` | Bloch angles and vectors, global-phase invariance, both poles, signed Larmor precession, Table 2.1 and Fig. 2.1. Azimuth is conventionally zero at the poles. |
| `measurement.py` | Born rule, guarded single-qubit measurement, impossible postselection, degenerate Luders measurement versus refinement, X-basis and joint Pauli measurements, register marginals, a zero-count confidence limit, Fig. 2.2. |
| `decoherence.py` | Phase-flip and amplitude-damping Kraus maps, p=0, 1/2, 1 limits, state-dependent purity, and the independent Markovian T1/T2/Tphi model; Fig. 2.3. |
| `entanglement.py` | Bell states, partial traces, separable versus entangled correlations, complex rectangular Schmidt decompositions, discarded-weight/squared-overlap identities, Table 2.2 and Fig. 2.4. |
| `protocols.py` | Four superdense-coding messages; all four teleportation branches for each of 200 random states, exact correction phases, and Bob's unconditioned maximally mixed state. |
| `two_level_system.py` | Direct and analytic eigenvalues/weights, energy and gradients, independent-shot variance, Table 2.4, and Fig. 2.8. Reports original, endpoint-inclusive, and finer variational grids. |

Each script completes in a few seconds and contains assertions. `teleport(psi, rng=None)` remains compatible; optional `outcomes=(m0,m1)` selects a branch for testing. The selected branch is a conditional calculation, not a deterministic physical measurement.

The two-level figure retains the original 0,10,...,170-degree grid so it agrees with the revised caption. Printed comparisons include 180 degrees and separate the endpoint effect from mesh refinement. At lambda=1: exact E0=0.9801960973; original grid E=0.9959516753; inclusive ten-degree grid E=0.9804626115.

The notebook is generated from LaTeX. In the complete `doc/Book/BookFYS5419` tree, use:

```sh
python3 BookPrograms/tex_to_notebook.py Notebooks 2
jupyter nbconvert --to notebook --execute --inplace Notebooks/chapter2/chapter2.ipynb
```

Keep the closing program list in the chapter synchronized with this README. Optional independent checks are in `validation/validate_update.py` in the update package.

For the cut comparison, put `../chapter1` on the import path along with `../common`. The notebook does so automatically. In `two_level_system.py` the `ground_projector` method returns the full spectral projector at a crossing. `ground_weight` requires a unique ground state.
