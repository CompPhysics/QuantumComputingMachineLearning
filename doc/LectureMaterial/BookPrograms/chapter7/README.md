# Programs for Chapter 7

The authoritative prose is `../../chapter7.tex`. The notebook is generated from that file and these programs. Calculations use NumPy and matplotlib, with the existing shared modules from `../common`, `coupledcluster.py` from Chapter 3, `mapped_models.py` and `pauli_circuits.py` from Chapter 3, and `phase_estimation.py` and `qpe_models.py` from Chapter 5. Figures are saved in `../../BookFigures/chapter7/`.

| Program | Purpose | Approximate runtime on review machine |
|---|---|---|
| `refinement.py` | Fermionic prolongation, adiabatic paths, sampled gaps, midpoint evolution, threshold-time and long-tail checks | 7 s |
| `rodeo.py` | Ancilla circuit, exact and sampled filtering, Gaussian ensemble statistics, degenerate targets, detuning and restart costs | 10 s |
| `uccsd_sector.py` | Product-form UCCSD, complex-Hermitian energy/adjoint gradients, CCD/FCI comparison through 16 modes | 6 s |
| `pairing_pipeline.py` | Two starting resolutions, buffer/coupling scans, coarse-to-fine energy scan, filtering and exact-spectrum chosen-time benchmark | 40 s |
| `filters_compared.py` | Uniform-window QPE versus Gaussian filtering, per-attempt and restart costs, filtering a VQE state | 2 s |
| `other_models.py` | Lipkin, Heisenberg and Hubbard refinements; unfiltered two-stage lattice chain and coarse-state residuals | 12 s |
| `trotter_pipeline.py` | Product formulas, variable-step filtering and separate fixed-step eigenvector diagnostic | 70 s |
| `gate_budget.py` | Pauli constructions, pruning, exact Gaussian mean step count, finite-sequence endpoint layers and illustrative fault estimates | 1 s |
| `rodeo_checks.py` | Shared physical input checks; imported utility | — |
| `validate_rodeo.py` | 23 independent checks using quadrature, analytic examples, finite differences and convergence | 1–3 s |

Run from this directory, for example:

```sh
python3 validate_rodeo.py
python3 refinement.py
python3 rodeo.py
```

From `doc/Book/BookFYS5419`, regenerate the notebook with:

```sh
python3 BookPrograms/tex_to_notebook.py Notebooks 7
```

Run all notebook cells in order in a fresh kernel. The two longer demonstrations can exceed 30 seconds; the Trotter run averages 300 random time sets at four step bounds. They are kept as complete reproducible experiments. Runtimes vary by BLAS configuration; setting `OPENBLAS_NUM_THREADS=1` and `VECLIB_MAXIMUM_THREADS=1` can help for these small matrices.

## Conventions and interpretation

- Mode/qubit index is `2*level + spin_bit`, with spin bits 0 and 1, using the preceding chapters' ordering. `Prolongation.orbital` takes orthonormal orbital columns and forms determinant minors, including fermionic signs. Only the default appended-vacuum embedding is gate-free.
- `ResolutionRefinement.min_gap` samples 201 points; it is not a certified continuous lower bound. `time_to_overlap` requires the threshold at a grid point and the next three points; an incomplete trailing window does not qualify. Evolution uses 160 midpoint slices unless stated. Exact slice exponentials still have time-discretization error.
- `match_energy=True` changes only the fine Hamiltonian's scalar shift, hence only a global phase. It cannot improve a gap or fidelity. Approximate coarse states are allowed, but their residual and ground-space weight are exposed; refinement is not purification.
- The ancilla is the first tensor factor and its phase is `diag(1, exp(i*E*t))`. If `hI*I` is removed from the controlled Hamiltonian, use `E-hI` in that phase. Negative times use inverse evolution. Survival probabilities are even in time, but output-state phases need not be.
- `RodeoFilter.expected` computes ideal Gaussian acceptance-weighted statistics with the entire selected energy eigenspace. Its optional `target_energy` separates the desired eigenvalue from a detuned filter setting `E`. It rejects a custom evolution: use `prepare` or `scan` for that case. Impossible branches return a zero vector and probability zero; no accepted samples give undefined fidelity (`NaN`), not a fabricated state.
- `prepare` samples time sets and weights trajectories by acceptance; it does not sample hardware shots. `run` samples each ancilla measurement. `scan` also averages probabilities over times, without measurement noise. The refined scan window is chosen from the coarse scan. Chosen annihilation times still use exact eigenvalues as a benchmark.
- `expected_cost` includes early restart and an optional preparation cost in evolution-time units. It excludes scans, synthesis, routing, measurements and reset. High acceptance is not fidelity certification.
- QPE accepts the bin nearest the known target phase and uses exact spectral extrema to choose its time. The comparison is with one uniform-window QPE filter, not every possible QPE-based preparation method.
- `PairingSplit.evolution(dt)` uses `ceil(abs(t)/dt)` equal substeps of actual size `t/n`. The size varies with each random time. There is no generally common effective Hamiltonian. The separate fixed-step eigenvector calculation is a diagnostic, not a lower bound on the variable-step filter's infidelity.
- CNOT tables are explicit unoptimized constructions, not circuit depth. Finite sequences include endpoint diagonal layers; the Gaussian mean step count is computed from a convergent survival-probability sum. The UCCSD template at k=4 costs 1312 CNOTs, but its four active pair transfers cost 192. The six-transfer Chapter 6 ansatz costs 288 in the same JW construction (24 compact).
- The lattice chain passes unfiltered refined states onward. Rodeo results at each stage are assessed separately. The `2 -> 4 -> 8` interior-site grid is schematic, not an exactly fixed-length Dirichlet discretization.

Dense diagonalization, state vectors and backward-sweep gradients are classical validation tools. They do not demonstrate polynomial scaling or supply the measurement budget for hardware.
