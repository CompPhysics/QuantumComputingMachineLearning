# Chapter 6 programs

Run from any working directory with Python, NumPy and matplotlib; no quantum framework is required. The bootstrap imports the book's shared modules and Chapters 2–4 and 6. All arrays use the book's big-endian qubit convention.

| Program | Purpose | Approximate runtime |
|---|---|---:|
| `vqe.py` | Ansatz classes, exact/sampled energy, shift rules, BFGS, gradient descent and SPSA | 2 s |
| `vqe_measurement.py` | Local rotations, covariance-aware shot-noise prediction, selection bias, a squared-loss gradient check and marginal-reconstruction counterexamples | 4 s |
| `gradients.py` | Shift rules, finite-size gradient concentration and optimizer evaluation counts | 12 s |
| `vqe_models.py` | Small examples and four many-body models; recomputed Chapter 5 QPE grid errors | 55 s |
| `adapt_vqe.py` | Adaptive pools, model benchmarks and explicit stopping reasons | 18 s |
| `qaoa_basics.py` | QUBO mapping, MaxCut formulas, optimization and distributions | 5 s |
| `validation.py` | Independent analytic, symmetry, compilation and regression checks | 1 s |

Times measured on the review machine with one numerical-library thread; they vary by environment.

```bash
python3 BookPrograms/chapter6/validation.py
python3 BookPrograms/chapter6/vqe_models.py
```

Use these commands from `doc/LectureMaterial` of the course repository (`doc/Book/BookFYS5419` in the source tree of the notes); alternatively give absolute paths. The numbered results refer to equation/table labels in `chapter6.tex`.

## Interpretation and implementation limits

- Model optimization tables use **exact noiseless energies**, four restarts (two for eight-qubit Hubbard). Shot noise is demonstrated separately. Exact diagonalization supplies reference energies and the weak-coupling Hubbard reference.
- `PauliRotationAnsatz.state()` applies dense exact exponentials. `circuit()` accepts only a computational-basis reference and mutually commuting strings within each generator, and agrees up to global phase. General references and noncommuting sums require explicit preparation/synthesis; unsupported conversions raise `ValueError`.
- `VQE.gradient()` uses two-term shifts for a single two-eigenvalue gate, four terms for spectrum `{-1,0,1}`, and `2n` terms for the shared-angle n-qubit product family. Other spectra use a **noiseless** finite-difference fallback. With shots, use an implemented exact shift or SPSA; the fallback is rejected.
- Products of exact one-qubit marginals give the energy of their product density matrix. They miss the prepared state's correlations but still obey the global variational bound. The marginal objective is differentiated numerically, since its nonlinear products do not obey the ordinary single-gate two-term shift.
- SPSA uses two energies for its gradient and one for monitoring per step. Plots include the initial evaluation. `run_restarts` exposes both the winning run's `n_energy` and the sum over restarts, `total_n_energy`.
- `AdaptVQE.stop_reason` distinguishes `pool_gradient_threshold`, `operator_limit`, and `empty_pool`. A threshold is not an accuracy certificate. Pool scan measurement cost and generator normalization require separate analysis.
- QAOA angle wrapping in gamma is used only for integer cost differences; arbitrary real weighted costs are supported without that identification. Both gamma and beta are shared gate parameters. This script optimizes exact costs with finite differences.
- The independent validation covers the shared-angle bug, complex-phase sign, state tangents, product-marginal identity, covariance cancellation, safe compilation, Hubbard degeneracies, Lipkin parity, ADAPT statuses and a weighted QAOA optimum outside the unweighted angle period.

The notebook is generated from the chapter and these programs, not maintained independently. See `Notebooks/chapter6/README.md` for regeneration and execution details.

Use `QAOA.sample` in `qaoa_basics.py` to sample the four-vertex MaxCut ring at fixed angles. The average cut is 3 and an optimal cut occurs with probability 17/32. Chapter 10 uses its own `qaoa.py` and the energy-minimization convention.

## Section 6.7.4 · DMRG and VQE

Run from `doc/Book/BookFYS5419` in the full repository or from the directory containing BookPrograms.

```sh
python3 BookPrograms/chapter6/validate_mps_vqe.py
python3 BookPrograms/chapter6/mps_vqe_examples.py --csv results
```

- `mps_vqe.py` uses the two-site DMRG solver and the fermionic permutation and rotation circuits from Chapter 3, together with the compiled MPS inputs from Chapter 5. `Correction(trial("pairing", 2), reverse=True)` reverses the layer in both simulators. `Correction(trial("lipkin"), extended=True)` adds the conditional generator. Independent angle shifts handle the two positive generator gaps.
- `mps_vqe_examples.py` runs the zero-angle one-layer comparison, perturbed starts, Lipkin bounds and sampled optimization. It regenerates both Section 6.7.4 figures. The optional output directory receives six CSV tables for classical DMRG, paired VQE runs, accepted iterates, depth and starting-angle scans, the Lipkin extension and finite-shot SPSA.
- `vqe_readout.py` samples one shared score per qubit-wise commuting setting and includes covariances in the predicted variance. The scalar identity shift has zero measurement cost.
- `validate_mps_vqe.py` checks full-register gates, signed site order, sector and bond leakage, derivatives, evaluation counts, grouped readout, SPSA accounting and the independent Lipkin bound.
- `make_mps_vqe_notebook.py` generates the focused laboratory on standard output with `nbformat`. From `doc/Book/BookFYS5419` run `python3 BookPrograms/chapter6/make_mps_vqe_notebook.py > Notebooks/chapter6/mps_vqe.ipynb` and then execute all cells.

The matched runs use one fixed product or DMRG input, with every trainable angle initially zero. The optimization uses exact energies and BFGS with a gradient tolerance of 1e-7 and a 60-update limit. The separate depth scan uses up to 120 updates, eight paired seeds and a zero control. Readout precision is distinct from the 0.001 energy-error target. The sampled experiment uses 30 SPSA steps, two energies per step and one final independent measurement. Its exact score is computed after training. Numerical ties in DMRG truncation, line searches and random sampling can lead to small platform-dependent differences.
