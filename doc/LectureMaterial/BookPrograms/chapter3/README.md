# Programs for Chapter 3

The authoritative text is `../../chapter3.tex`. The notebook
`../../Notebooks/chapter3/chapter3.ipynb` is generated from it and this folder.
Programs require NumPy and Matplotlib; no quantum software framework is used.

| Program | Calculation and validation |
|---|---|
| `second_quantization.py` | Fermionic signs, anticommutators, Wick contractions, Slater–Condon elements, normal ordering and the two-mode Hamiltonian. |
| `fci.py` | Four-model benchmarks, actual CID versus CISD spaces, size consistency, dense-matrix Lanczos and the dimension tables. |
| `hartreefock.py` | Complex orbital algebra, density mixing, projector and stationarity convergence checks, stability matrices and Thouless states; Lipkin, pairing and Hubbard examples. |
| `trotter.py` | BCH orders and Lie–Trotter/Strang error scaling. |
| `coupledcluster.py` | CCD with projected-residual checks; UCC and ordered product formulas; direct sector construction for the benchmark calculations. |
| `validation.py` | Independent full-matrix checks of signs, complex CCD equations and BCH termination; HF curvature, fragment additivity, CI dimensions, spin sectors and a UCC energy-error counterexample. |

Shared modules are in `../common/`. Figures are written as PDF and PNG to
`../../BookFigures/chapter3/`. The numerical tables retain their original
values except that the HF pairing iteration count is now one, reflecting
the revised convergence criterion; CI dimensions and the magnetization
normalization in the text are corrected.

Run each program with a Python installation containing NumPy and Matplotlib.
`validation.py` imports those same modules. Measured runtimes in the review
environment were about 19 s for `fci.py`, 11 s for `coupledcluster.py`, 5 s for
`hartreefock.py` and under 1 s for the other programs in the first table. They depend on BLAS
configuration; excessive threading can slow these small matrices substantially.

## Important conventions

- Mode 0 is the leftmost occupation bit. Operator lists are written in algebraic
  order and applied from right to left.
- CCD assumes that the first N orbitals are occupied. `residual(t)` is the Jacobi
  numerator R; the actual projected residual is `R - D*t`.
- HF and CCD raise `RuntimeError` if iteration fails. HF stationarity is distinct
  from local stability and global minimality.
- UCC uses real amplitudes and `A - A.conj().T`. Products are written in generator
  order, so the last generator acts first within a Trotter step.
- `pairing_ucc` uses the seniority-zero sector for pair-only generators and the
  full particle-number sector for singles/general doubles. All three zero-start
  optimizations reach the tabulated energy; this is not a global optimality proof.
- A seniority-zero reduction rejects the pair-breaking interaction (`f != 0`).
- For Heisenberg spins, `|0>` is up and `|1>` is down. This differs from interpreting
  `|1>` as an occupied fermionic orbital.

## Programs of Sections 3.7 and 3.8 (from fermions to qubits; circuits and measurements)

These programs come from the chapter on mapping many-body Hamiltonians to
qubits of the quantum-computing book (chapter 4 of `doc/Book`), which the
lecture notes condense into Sections 3.7 and 3.8. They print and plot all of
that chapter, more than the two sections reproduce.

| Program | Calculations and checks |
|---|---|
| `jw_basics.py` | Jordan–Wigner identities, generic **real** integral counts, parity/BK comparison, bosonic cutoff algebra and the pairing weight histogram. |
| `mapped_models.py` | Four Lipkin encodings, pairing encodings, Hubbard orderings and fixed-spin wrap-hop signs, spin-ring boundary condition, sector spectra, tapering, norm bounds and measurement groups. |
| `pauli_circuits.py` | Pauli rotations, Trotter steps, dynamics, orbital and pair gates, grouped measurements and variances, Lipkin mean fields and the four-gate UCC example. |
| `validation_mapping.py` | Independent complex-matrix, basis-permutation, symmetry-sector, circuit and exact outcome-statistics checks. |

Shared dependencies are in `../common/`. The circuit program also uses
`../chapter3/hartreefock.py` and `../chapter3/coupledcluster.py` to recompute
comparison energies.

### Conventions and limits

- Qubit/mode 0 is the leftmost tensor factor. An occupied mode or pair level
  is `|1>`; for physical Heisenberg spins `|0>` is spin up, with `Sz = Z/2`.
- Y-basis measurement applies `S.dagger()` first, then H: matrix `H @ S.dagger()`.
- `pauli_rotation` omits the global phase of an identity string.
  `trotter_step` similarly omits the identity coefficient. Restore this phase
  for exact operator comparisons and coherent control/phase estimation.
- Trotter strings act in dictionary insertion order; `order` is 1 or 2.
  A completed number-conserving pair rotation can preserve a sector even
  though its individual Pauli factors do not.
- `compact_pairing` is defined once in `mapped_models.py` and re-exported by
  `pauli_circuits.py`. It rejects `f != 0` because that reduction is not exact.
- `one_hot_encoding` and `binary_encoding` support complex Hermitian matrices.
  The one-hot spectrum must be restricted to one excitation; binary padding
  defaults to an energy above the physical spectrum.
- The four-level shot table uses **two pairs**. `measurement_variances`
  includes covariances within each group; the identity has no sampling cost.
- `ucc_pair_circuit` applies `(0,2), (0,3), (1,2), (1,3)` chronologically.
  Agreement of locally optimized energies with full UCC is an observed
  benchmark, not proof of equal ansatz families or global optimization.
- The dense educational BK mapper explicitly supports at most eight modes.

## Sections 3.9 and 3.10 · DMRG, matrix product states and circuits

Start with `dmrg_mps.ipynb` in `Notebooks/chapter3`, then use
`mpo_circuits.ipynb`. Chapters 4–7 reuse these programs for time
evolution, phase estimation, variational optimization and filtering.

| Program | What to check |
|---|---|
| `dmrg.py` | Two-site finite-system sweeps with local charge constraints. Compare the energy change at a fixed cap with the change when increasing the cap. |
| `dmrg_models.py` | Four model Hamiltonians as matrix product operators. The exact small-system solver supplies independent reference values. |
| `mps_tools.py` | Schmidt weights, compression of a known vector, canonical form and coherent preparation. Dense unitaries model ideal preparation before synthesis. |
| `dmrg_examples.py` | Four-model comparison, twelve-spin chain and the block truncation experiment from Chapter 12. The laboratory also runs a forty-spin example without a dense state vector. |
| `mpo_pauli.py` | Compare Pauli coefficients extracted from local tensors with those from an independent mapping. |
| `orbital_order.py`, `order_scan.py` | Change fermionic ordering with the exchange signs and compare all 8! orders of the Hubbard ring. |
| `line_gadgets.py`, `mpo_circuits.py` | Test nearest-neighbour circuits and count CNOTs for the same ordered evolution step. |

The four-doublet Lipkin benchmark uses ε = 2, V = −1/3 and W = −1/4.
For the autoencoder comparison, `lipkin_block()` switches to eight
doublets with ε = 1, W = 0 and V = −1.2/7. The latter chapter denotes
the coupling by χ, so D denotes the number of retained block states.
For a block of four doublets the optimal rejection probabilities are
0.00630626 for D = 2 and 0.00000115335 for D = 4. The same code reports
the loss of a successive SVD pass and the infidelity of an energy-optimized
MPS. These are different objectives.

## Run the checks and rebuild the notebooks

From `doc/Book/BookFYS5419`, run the checks with NumPy and Matplotlib.

```sh
python3 BookPrograms/chapter3/validation.py
python3 BookPrograms/chapter3/validation_mapping.py
python3 BookPrograms/chapter3/validate_dmrg.py
python3 BookPrograms/chapter3/validate_mpo.py
```

The laboratory generators require `nbformat`. Regenerating the notebooks
replaces their saved outputs. Run all cells in a fresh kernel afterwards.
Rendering TikZ also requires `pdflatex` and either `pdftoppm` or Ghostscript.

```sh
python3 BookPrograms/tex_to_notebook.py Notebooks 3
python3 BookPrograms/chapter3/make_dmrg_notebook.py > Notebooks/chapter3/dmrg_mps.ipynb
python3 BookPrograms/chapter3/make_mpo_notebook.py > Notebooks/chapter3/mpo_circuits.ipynb
```
