# Programs for Chapter 7

The source is `../../chapter7.tex` with `../../lipkin_comparison.tex` and `../../ring_comparison.tex`. The notebook is generated from that file and these programs. Calculations use NumPy and matplotlib, with the existing shared modules from `../common`, `coupledcluster.py` from Chapter 3, `mapped_models.py` and `pauli_circuits.py` from Chapter 3, and `phase_estimation.py` and `qpe_models.py` from Chapter 5. Figures are saved in `../../BookFigures/chapter7/`.

| Program | Purpose | Approximate runtime on review machine |
|---|---|---|
| `refinement.py` | Fermionic prolongation, adiabatic paths, sampled gaps, midpoint evolution, threshold-time and long-tail checks | 7 s |
| `rodeo.py` | Ancilla circuit, exact and sampled filtering, Gaussian ensemble statistics, degenerate targets, detuning and restart costs | 10 s |
| `uccsd_sector.py` | Product-form UCCSD, complex-Hermitian energy/adjoint gradients, CCD/FCI comparison through 16 modes | 6 s |
| `pairing_pipeline.py` | Two starting resolutions, buffer/coupling scans, coarse-to-fine energy scan, filtering and exact-spectrum chosen-time benchmark | 40 s |
| `filters_compared.py` | Uniform-window QPE versus Gaussian filtering, per-attempt and restart costs, filtering a VQE state | 2 s |
| `pairing_comparison.py` | Finite-shot comparison across Chapters 4–7, including training, grid scans and readout | 2 s |
| `pairing_dynamics.py`, `pairing_spectra.py`, `pairing_vqe.py`, `pairing_rodeo.py` | NumPy modules for the comparison in Section 7.5.3 | — |
| `validate_pairing_comparison.py` | Ten additional checks of the comparison in the two-pair sector | 1 s |
| `make_pairing_notebook.py` | Generate the separate laboratory notebook using nbformat | 1 s |
| `other_models.py` | Lipkin, Heisenberg and Hubbard refinements; unfiltered two-stage lattice chain and coarse-state residuals | 12 s |
| `nucleation.py` | Nucleation of the transverse-field Ising model (Sec. 7.7): seed, growth stages on chains and grids, first-order and symmetric steps on a register that grows with the lattice, even-sector gaps, free-fermion modes, sufficient conditions on time and steps, the 3 x 4 lattice | 30 s |
| `nucleation_compared.py` | Free-fermion form of the growth circuit (`GaussianChain`, up to 96 sites), growth against all bonds at once at equal time and against the chain length, rodeo filtering of prepared and unprepared inputs with restart costs, growth by levels (pairing) and by dimers (Heisenberg ring) against refinement | 20 s |
| `optimized_nucleation.py` | `LayeredAnsatz` with backward-sweep gradients, Hamiltonian-variational ansatz for the Ising chain, staged optimization of the growth circuit from product-formula warm starts | 30 s |
| `trotter_pipeline.py` | Product formulas, variable-step filtering and separate fixed-step eigenvector diagnostic | 70 s |
| `gate_budget.py` | Pauli constructions, pruning, exact Gaussian mean step count, finite-sequence endpoint layers and illustrative fault estimates | 1 s |
| `rodeo_checks.py` | Shared physical input checks; imported utility | — |
| `validate_rodeo.py` | 30 independent checks using quadrature, analytic examples, finite differences and convergence (seven of them for the nucleation programs) | 1–3 s |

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

## The finite-shot comparison in Section 7.5.3

Run `python3 pairing_comparison.py` for Tables 7.5 and 7.6 and Figure 7.11, then `python3 validate_pairing_comparison.py`. The standalone laboratory `../../Notebooks/chapter7/pairing_comparison.ipynb` varies the clock, splitting and measurement budgets. Every method begins with the same determinant. The adaptive rodeo scan sees measured counts and QPE reports all readings through a median. The exact energy is for scoring. The four-angle VQE optimizes sampled energies and uses a fresh measurement batch. These choices differ from the known-energy state filtering exercises.

## Conventions and interpretation

- Mode/qubit index is `2*level + spin_bit`, with spin bits 0 and 1, using the preceding chapters' ordering. `Prolongation.orbital` takes orthonormal orbital columns and forms determinant minors, including fermionic signs. Only the default appended-vacuum embedding is gate-free.
- `ResolutionRefinement.min_gap` samples 201 points; it is not a certified continuous lower bound. `time_to_overlap` requires the threshold at a grid point and the next three points; an incomplete trailing window does not qualify. Evolution uses 160 midpoint slices unless stated. Exact slice exponentials still have time-discretization error.
- `match_energy=True` changes only the fine Hamiltonian's scalar shift, hence only a global phase. It cannot improve a gap or fidelity. Approximate coarse states are allowed, but their residual and ground-space weight are exposed; refinement is not purification.
- The ancilla is the first tensor factor and its phase is `diag(1, exp(i*E*t))`. If `hI*I` is removed from the controlled Hamiltonian, use `E-hI` in that phase. Negative times use inverse evolution. Survival probabilities are even in time, but output-state phases need not be.
- `RodeoFilter.expected` computes ideal Gaussian acceptance-weighted statistics with the entire selected energy eigenspace. Its optional `target_energy` separates the desired eigenvalue from a detuned filter setting `E`. It rejects a custom evolution: use `prepare` or `scan` for that case. Impossible branches return a zero vector and probability zero; no accepted samples give undefined fidelity (`NaN`), not a fabricated state.
- `prepare` samples time sets and weights trajectories by acceptance; it does not sample hardware shots. `run` samples each ancilla measurement. `scan` also averages probabilities over times, without measurement noise. The refined scan window is chosen from the coarse scan. Chosen annihilation times still use exact eigenvalues as a benchmark.
- `expected_cost` includes early restart and an optional preparation cost in evolution-time units. It excludes scans, synthesis, routing, measurements and reset. High acceptance is not fidelity certification.
- In `filters_compared.py`, QPE accepts the bin nearest the known target phase and uses exact spectral extrema to choose its time. The comparison is with one uniform-window QPE filter, not every possible QPE-based preparation method.
- `PairingSplit.evolution(dt)` uses `ceil(abs(t)/dt)` equal substeps of actual size `t/n`. The size varies with each random time. There is no generally common effective Hamiltonian. The separate fixed-step eigenvector calculation is a diagnostic, not a lower bound on the variable-step filter's infidelity.
- CNOT tables are explicit unoptimized constructions, not circuit depth. Finite sequences include endpoint diagonal layers; the Gaussian mean step count is computed from a convergent survival-probability sum. The UCCSD template at k=4 costs 1312 CNOTs, but its four active pair transfers cost 192. The six-transfer Chapter 6 ansatz costs 288 in the same JW construction (24 compact).
- The lattice chain passes unfiltered refined states onward. Rodeo results at each stage are assessed separately. The `2 -> 4 -> 8` interior-site grid is schematic, not an exactly fixed-length Dirichlet discretization.

- Nucleation (Sec. 7.7) uses the Ising convention of Eq. (4.tfim), `H = -J sum ZZ - h sum X`; the article (arXiv:2609.37527) has `+J`, which on a bipartite lattice is the same problem after flipping one sublattice. `IsingNucleation` keeps the state on the sites present (register order = increasing site label); "edges" of a stage are all bonds that touch a new site. Targets and gaps are those of the even-parity sector (`prod X = +1`), built in the X basis; the odd-parity partner of the ordered phase is never reached. `order=2` is the first-order circuit with half of the last layer of X rotations of each stage moved to its beginning: same two-qubit gates.
- `continuum(T, dt)` is the symmetric formula with a small step (default 0.05; error floor about 2e-6 in the missing overlap at twelve sites, 1e-7 at 0.025), not an exact time-ordered exponential. `chain_modes` and `GaussianChain` are specific to open chains with nearest-neighbor bonds; `GaussianChain.ground(..., flip=True)` occupies the lowest mode (odd parity), and fidelities take the larger of the two parities because the sign of the near-zero mode is not fixed numerically.
- "All bonds at once" is implemented as a one-stage nucleation from a one-site seed. Equal-time comparisons divide the total time equally among the stages. The size scan uses a step of 0.1.
- Rodeo costs in `nucleation_compared.py` are evolution times per accepted state (`RodeoFilter.expected_cost`) with the exact target energy; controlled-evolution gate overhead, scans and seed loading are not included.
- `optimized_nucleation.py`: one angle each for bulk bonds, edge bonds and X rotations per layer and stage (3 K L parameters); warm start = product formula with the given step, then stage-by-stage BFGS on the energy of the lattice reached, then all angles on the final energy (200 iterations each). The landscapes have many minima: the L = 2 results change with the warm start and with the BLAS library; only L = 1 failing and L = 3 succeeding was reproducible across machines. The table in the chapter gives ranges.

Dense diagonalization, state vectors and backward-sweep gradients are classical validation tools. They do not demonstrate polynomial scaling or supply the measurement budget for hardware.

## The four energy laboratories

Section 7.5 uses the common routines in `energy_benchmark.py` and model-specific state preparation, measurement and propagation. Run from this directory to reproduce the experiments, the joint table and the checks.

```sh
python3 pairing_comparison.py
python3 lipkin_comparison.py
python3 ring_comparison.py --output results
python3 -m unittest discover -s . -p 'validate_*.py'
```

`results/four_model_results.csv` includes the seeds, hit counts, intervals, estimator errors, preparations and gate estimates. The initial and revised budgets are different experiments. The estimates assume ideal gates and omit hardware routing. See [the laboratory guide](../../Notebooks/chapter7/README.md) to rebuild the four notebooks independently.

The ring laboratories use separate random streams for selecting the QPE shot count on pilot trials and scoring it on fresh trials. `gate_budget.py` reports the full distribution of UCCSD Pauli weights before pruning.

## Section 7.7.8 · DMRG inputs for refinement, nucleation and rodeo

From `doc/Book/BookFYS5419` or from the extracted package root, run

```sh
python3 BookPrograms/chapter7/validate_mps_rodeo.py
python3 BookPrograms/chapter7/mps_rodeo_examples.py --csv results
```

The example program writes two figures into `BookFigures/chapter7` and, if requested, six CSV tables into the directory specified by `--csv`.

- `mps_paths.py` builds DMRG inputs with the Chapter 3 solver and uses Chapter 5 state preparation. The Chapter 6 VQE controls reuse one set of optimized parameters after training. `Paths(name, chi)` fixes the decoupled and projected Hamiltonians while changing the old block. The added dimer is always solved at full cap. Pairing uses two pairs on three levels and an empty fourth level. `Paths.evolve("refine")` and `Paths.evolve("grow")` default to T=5 and 40 midpoint slices. Use `exact=True` to remove splitting error within a slice. These exact exponentials are unpriced.
- `mps_projector.py` implements one exponential of the projected coarse operator, using real Gray-code loaders, a diagonal phase and their inverses. All coarse columns count, including zero coefficients. The controlled evolution always retains the absolute energy origin. Only the uncontrolled preparation may omit a global phase.
- `mps_filter.py` averages ancilla-zero branches before normalization and samples independent attempts. Times are signed uniform grid multiples of 1/8 with magnitude indices 1 through 32. This experiment is distinct from the Gaussian calculations in `rodeo.py`.
- `mps_rodeo.py` selects the first length from 0 through 100 meeting the 0.9999 conditional ground-weight target. A miss returns `None` in `first_hit` and `reached=False` in the summary. Misses in the summary are evaluated at the limit. The default is two symmetric substeps per grid interval. With `r=0` use the exact propagator on the same grid, with unpriced CNOTs for nonzero cycles.
- `mps_rodeo.hubbard_dimer_costs()` independently constructs the growth states of Sections 7.5.5 and 7.7.8 and compares them up to phase. The six-CNOT dimer circuit saves 338 CNOTs on every attempt. Divide by the eight-cycle acceptance to find the saving per accepted copy.
- `validate_mps_rodeo.py` performs 16 checks including direct enumeration of short histories, signed permutations, the physical projector circuit and a seven-CNOT Hubbard symmetry control.
- `make_mps_rodeo_notebook.py` writes the focused lab to stdout. From `doc/Book/BookFYS5419` run `python3 BookPrograms/chapter7/make_mps_rodeo_notebook.py > Notebooks/chapter7/mps_rodeo.ipynb` and execute all cells.

The CNOT prices assume ideal gates, unrestricted connectivity and immediate restart. The classical calculation, variational training, search for a resonance, final measurement, routing and reset time are separate. Exact diagonalization sets the benchmark resonance and scores accepted states. The tiny projected reference circuit also uses the coarse eigensystem. The data include a detuned experiment with the DMRG energy. Computational basis ordering and phase conventions agree with the four Chapter 7 energy laboratories.
