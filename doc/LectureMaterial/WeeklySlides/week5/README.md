# Week 5, Thursday February 18, 2027

**The variational quantum eigensolver**

First iteration (3 December 2026). Weeks 5, 6 and 7 are dedicated to the VQE and its family of methods; the material enters the first midterm.

## Semester plan

Topics in `README.md` of the course repository (title *Getting started with the VQE algorithm*):

- Quantum gates and operations and simple quantum algorithms
- Discussion of the VQE algorithm and discussions of project 1
- Simple one-qubit and two-qubit Hamiltonians

## Sections of the slides

1. Reminder: two Hamiltonians as Pauli strings
2. The variational quantum eigensolver (variational principle, ansatz, basic steps)
3. Measurements: why we measure all qubits (basis changes, joint outcomes against single-qubit statistics, the one-qubit readout of Hundt's section 6.11)
4. The VQE for the one-qubit Hamiltonian (circuits, energy, shots)
5. Gradients and the parameter-shift rule (derivation, gradient descent)
6. The VQE for the two-qubit Hamiltonian (ansatz, the two measurement circuits, shots, what single-qubit statistics would give)
7. Summary and exercises (three theoretical and three computational exercises, exercise session of February 18)

## Material

- Lecture notes: chapter 6, Sections 6.1-6.3, 6.4 (with 6.4.1 and 6.4.2), 6.5.1, 6.5.3 and 6.6; Section 3.8.4; Appendix A.5
- Material of spring 2026: `doc/src/week5/week5.do.txt` (slides 13-26 and 31-56), `doc/src/week6/week6.do.txt` (slides 3-19) and
  `doc/src/week7/Latexfiles/measurenotes.tex` (why all qubits are measured) in the course repository. The derivation of the parameter-shift
  rule was rewritten. The one-qubit readout with SWAP and CNOT transformations (week 5 slides 27-30 and 60-61, week 6 slides 23-38) is
  reduced to one slide which explains it and why it is not used.
- Not included: quantum phase estimation (weeks 8-10)

## Files

| File | Content |
|---|---|
| `week5.tex` | Beamer slides, the source of everything else |
| `week5.pdf` | The compiled slides |
| `week5.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week5.tex`, never edited by hand |
| `figures/` | `vqe.png` (overview of the VQE, from Tilly et al., Physics Reports 986, 1 (2022)), `marginals.png` and `smallvqe.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last two code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week5 --execute
    cd week5 && pdflatex week5 && pdflatex week5
