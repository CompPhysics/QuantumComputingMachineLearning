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
