# Programs for Chapter 5

Run from `doc/LectureMaterial` of the course repository (`doc/Book/BookFYS5419` in the source tree of the notes), with Python 3, NumPy and matplotlib:

```sh
python BookPrograms/chapter5/qft.py
python BookPrograms/chapter5/phase_estimation.py
python BookPrograms/chapter5/qpe_models.py
python BookPrograms/chapter5/hhl.py
python BookPrograms/chapter5/validation.py
python BookPrograms/chapter5/mps_qpe_examples.py
python BookPrograms/chapter5/validate_mps_qpe.py
```

Each script runs numerical assertions. Plotting scripts regenerate the figures in `BookFigures/chapter5`. The notebook is generated from the authoritative `chapter5.tex`; avoid editing its prose independently:

```sh
python BookPrograms/tex_to_notebook.py Notebooks 5
```

The generator also renders the TikZ circuits when a TeX installation and a PDF-to-PNG renderer are available. Notebook execution needs IPython/Jupyter and nbformat in addition to the numerical dependencies.

| Program | Scope |
|---|---|
| `qft.py` | Positive-phase Fourier matrix, gate circuit, product-state identity, inverse and no-swap conventions, gate counts and approximate QFT. |
| `phase_estimation.py` | Controlled-matrix and spectral QPE, stable Dirichlet probabilities, signed energy conversion including a branch-cut example, safe Pauli-norm time choice, recycled-control QPE. The spectral method uses an FFT instead of allocating a dense clock Fourier matrix. |
| `qpe_models.py` | One- and two-qubit examples; Lipkin, pairing, Hubbard and Heisenberg energies; Trotter budget; overlaps and spectroscopy. Histogram windows use their stated energy width. Sector diagonalization checks that the sector is invariant. |
| `hhl.py` | Signed Hermitian linear systems, uniform/sine clocks, explicit reciprocal cutoff, exact and inexact examples, Poisson and real-frequency resolvents. |
| `validation.py` | Independent complete-unitary and conditional-state checks, complex eigenbases, iterative superpositions, global phases under control, HHL normalization, mixed-source Poisson, complex-frequency Hermitian embedding and invalid inputs. |
| `mps_preparation.py` | Real isometries as uniformly controlled rotations, Gray cycles, reusable bond qubits and a signed Hubbard permutation. |
| `mps_qpe.py` | DMRG, sector projections, exact clock kernels, fixed energy windows, repetition budgets and a first-order Heisenberg simulation. |
| `mps_qpe_examples.py` | Table 5.11, Figs. 5.11 and 5.12, and the numerical examples in Section 5.6.4. |
| `validate_mps_qpe.py` | Independent preparation, clock, repetition and Trotter checks. |

These are **classical educational simulators**, not scalable quantum solvers. Dense diagonalization constructs exact eigenvectors and propagators. HHL selects its time and inversion constant from the known spectrum; no efficient hardware implementation of those choices, the sine-window preparation or the multiplexed reciprocal rotation is claimed. Shared dependencies are `BookPrograms/common/` and the Chapter 3 modules. No Qiskit or PennyLane is used.

## Conventions and public behavior

- Qubit 0 is the leftmost, most significant bit. QPE controls precede the system; control 0 applies the largest power. HHL has ancilla first, then clock, then system.
- QFT uses the **positive** exponential; its inverse corresponds to `numpy.fft.fft(..., norm="ortho")`.
- QPE uses `U=exp(-iHt)` and `E=-2*pi*signed_phase/t`. HHL uses `U=exp(+iAt)` and the opposite eigenvalue-conversion sign.
- Removing a known identity term requires adding its energy back. Its phase is observable under coherent control.
- `PhaseEstimation.estimate()` returns the mode of the **simulated distribution**. It is not a simulated single measurement and its returned probability is not a hardware output.
- `iterative_phase_estimation(..., repeats=1)` preserves the collapsed system between rounds and accepts superpositions. Odd `repeats>1` uses independently supplied copies of the same eigenstate for majority voting; other inputs are rejected.
- `choose_time` rejects constant Hamiltonians because their energy is already known, as well as invalid safety margins and non-Hermitian coefficients. Matrix APIs validate dimensions and Hermiticity/unitarity.

## HHL output quantities

For final amplitudes `v[a,k,:]`, `run(b)` records:

| Attribute/method | Meaning |
|---|---|
| `success` | `p_a`, probability of ancilla 1, with any clock outcome. |
| `rho` | System density matrix after ancilla-only postselection, tracing out the clock. |
| `ancilla_fidelity` | Fidelity of `rho` with the exact normalized solution. |
| `joint_success` | `p_a0`, probability of ancilla 1 **and** clock zero. |
| `clock_reset` | Conditional probability `p_a0/p_a`. |
| `x_unnormalised`, `x` | `v[1,0,:]` and its normalized state, respectively. |
| `fidelity` | Fidelity conditional on **both** outcomes. |
| `solution(norm_b=None)` | Simulator reconstruction `norm_b*x_unnormalised/C`; defaults to the norm of the input supplied to `run`. Full-vector hardware readout needs tomography. |
| `residual` | Relative residual `norm(A@solution()-b)/norm(b)`. |
| `bracket()` | Normalized-source coherent overlap `vdot(b_normalized,x_unnormalised)/C`, approaching `<b|A^-1|b>`; not obtainable from success counts alone. |

Clock labels with absolute value below `C`, including zero, receive zero success amplitude. This is a **hard spectral cutoff**, not the smooth regularization of the original HHL complexity analysis. The sine window suppresses tails but does not eliminate finite-clock errors. The efficient classical Householder application avoids a dense clock matrix; it is not a hardware gate synthesis.

A non-Hermitian matrix (including `omega+i*eta-H`) is rejected. Use the Hermitian block matrix shown in Chapter 5; `validation.py` demonstrates it for a small complex-frequency resolvent. A singular matrix, zero source, invalid window, aliased time, or inadmissible `C` is rejected explicitly.

## Section 5.6.4 · A DMRG input for phase estimation

Use `trial(name, chi)` with `lipkin`, `pairing`, `heisenberg` or `hubbard`.
The default `chi=None` loads a basis state directly. Cap one runs a fresh
DMRG calculation, which can select a different determinant. Basis kets
take only X gates in the final order. The larger caps use the real
isometry synthesis of `mps_preparation.py`. For Hubbard, the conversion
from site to spin order uses six adjacent fermionic exchanges. The count
includes those 24 CNOTs. Virtual wires can be reused after preparation.
Small differences can arise from choices of singular vectors at degeneracy.

Use `inverse_probability(tr.circuit, phi)` in `mps_preparation.py` to
reverse the preparation on a physical input `phi`. Testing zero on
all wires measures the overlap with a single state. In Section 12.7.3
a latent register is left free, so a whole subspace can pass the test.

For a trial `tr`, `analyse(tr, m=8)` accepts the single bin nearest the exact
sector energy. `analyse(tr, m=8, tolerance=0.1)` accepts all bins within
0.1 of that energy. The output distinguishes

- `overlap`, the initial ground-space weight,
- `probability`, the total accepted clock probability,
- `joint`, the ground contribution to that probability,
- `fidelity`, their ratio after conditioning, undefined for zero acceptance,
- `mean_runs` and `runs95`, the mean wait and the independent-trial budget
  for at least one hit with probability at least 0.95.

To move the clock origin by half a bin without changing its resolution,
set `shift = analyse(tr)["spacing"]/2` and compare the eight-bit result with
`analyse(tr, origin_shift=shift)`. The shift is in energy units, affects
both phase accumulation and decoding and must leave all sector energies
inside the signed phase interval. An empty acceptance window gives
zero probability, infinite mean wait and undefined fidelity.

The known energy and projector are benchmark information. For the exact
clock experiments, the non-preparation CNOT cost is a variable in a
sensitivity analysis. `heisenberg_step(tr, r, m)` instead compiles a
first-order Pauli product for each base unitary, runs its controlled
powers, and counts a specified implementation including the inverse QFT.
The modal reading can differ from the desired bin. Counts assume ideal
gates, unrestricted connectivity and no fusion between rotations. No
noise, routing, classical optimization, hardware execution or error
correction is included.

To obtain the four data tables and regenerate both plots, start in
`doc/Book/BookFYS5419` and run

```sh
cd BookPrograms/chapter5
python3 -c "import mps_qpe_examples as e; e.main('../../results')"
```

The files `mps_qpe_inputs.csv`, `mps_qpe_clocks.csv`, `mps_qpe_costs.csv`
and `mps_qpe_trotter.csv` contain the eight-bit results, clock and
acceptance scans, CNOT comparisons, and Trotterized Heisenberg examples.
An empty window is marked with zero probability, infinite mean wait and
undefined conditional fidelity. To regenerate the separate lab, run from
`doc/Book/BookFYS5419` and execute all cells in order.

```sh
python3 BookPrograms/chapter5/make_mps_qpe_notebook.py > Notebooks/chapter5/mps_qpe.ipynb
```
