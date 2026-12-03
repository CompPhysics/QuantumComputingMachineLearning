# Week 6, Thursday February 25, 2027

**The Lipkin model with the VQE and the ADAPT-VQE**

First iteration (3 December 2026). Weeks 5, 6 and 7 are dedicated to the VQE and its family of methods; the material enters the first midterm.

## Semester plan

Topics in `README.md` of the course repository (title *Implementing the VQE with measurements and evaluation of gradients*); the 2027 plan
for this week is the Lipkin model with the VQE and the ADAPT-VQE.

## Sections of the slides

1. The Lipkin model (Hamiltonian, quasispin, matrices for two and four particles)
2. The Lipkin model on qubits (one qubit per doublet, Pauli strings for N = 2 and N = 4, symmetries)
3. Circuits from exponentials of Pauli strings (CNOT, R_z, CNOT and changes of basis; the pair excitation; the VQE for two particles)
4. Measurements on all qubits (three settings for sixteen strings; why all qubits)
5. The VQE for four particles (mean field, pair excitations, a BFGS minimizer)
6. The ADAPT-VQE (algorithm, pool, measured gradients, seven gates for four particles, interaction strength)
7. Summary and exercises (four theoretical and two computational exercises, exercise session of February 25)

Parameters: epsilon = 2, V = -1/3, W = -1/4 (lecture notes); exact energies -2.027588 (N = 2) and -4.212877 (N = 4).
Convention: |0> is the lower level of a doublet, so that the reference state is |00...0> (the 2026 slides used |0> for the upper level).

## Material

- Lecture notes: Sections 3.3.1, 3.5.4, 3.7.4, 3.8.1 and 3.8.4; chapter 6, Sections 6.3, 6.4, 6.5.3, 6.7.1-6.7.2 and 6.8
- Material of spring 2026: `doc/src/week7/week7.do.txt` (slides 8-36; the same Lipkin slides are in `week6.do.txt`, slides 39-52) and
  `doc/src/week8/week8notebook.do.txt` (VQE for the Lipkin model) in the course repository
- Not included: Section 6.7.3 (phase estimation and VQE compared) and Section 6.9 (QAOA)

## Files

| File | Content |
|---|---|
| `week6.tex` | Beamer slides, the source of everything else |
| `week6.pdf` | The compiled slides |
| `week6.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week6.tex`, never edited by hand |
| `figures/` | `lipkin.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last two code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week6 --execute
    cd week6 && pdflatex week6 && pdflatex week6
