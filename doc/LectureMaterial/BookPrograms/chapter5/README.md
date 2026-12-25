# Programs for Chapter 5

Run from `doc/LectureMaterial` of the course repository (`doc/Book/BookFYS5419` in the source tree of the notes), with Python 3, NumPy and matplotlib:

```sh
python BookPrograms/chapter5/qft.py
python BookPrograms/chapter5/phase_estimation.py
python BookPrograms/chapter5/qpe_models.py
python BookPrograms/chapter5/hhl.py
python BookPrograms/chapter5/validation.py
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
