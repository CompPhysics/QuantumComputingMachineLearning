# Week 15, Thursday May 13, 2027

**Quantum neural networks: geometry, barren plateaus and differential equations**

First iteration (5 December 2026). Weeks 14 to 17 are on quantum neural networks and Boltzmann machines.

## Semester plan

The 2027 plan for this week is quantum neural networks continued: the geometry of the training, barren plateaus, and physics-informed quantum neural networks for differential equations.

## Sections of the slides

1. The geometry of the circuit states (the quantum Fisher information, its rank and what it tells before any training)
2. The natural gradient (derivation, the relation to imaginary-time evolution and stochastic reconfiguration, the ground state of an Ising chain)
3. Barren plateaus (origin, sources, the variance of the gradient for a local and a global cost, strategies)
4. Physics-informed quantum neural networks (derivatives with respect to the input from the general shift rule, the Poisson equation with one, two and three layers, what the method can do; checks with Qiskit and the QDK)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of May 13)

Numbers: rank of the Fisher information 6 of 8 for one input, 8 averaged over eight inputs. Steps to E - E0 < 0.001 from six starts (rate 0.2): gradient descent 62, stuck, 19, 135, stuck, 71; natural gradient 49, 69, 42, 27, 96, 37. Variance of the gradient for n = 2, ..., 8 qubits and n layers: factor 2.1 per qubit (local cost) and 4.1 (global cost). Poisson equation: L2 error 1.6e-1 (L = 1), 2.0e-10 (L = 2), 1.2e-2 (L = 3), as in Table 11.7 of the lecture notes.

## Material

- Lecture notes: Chapter 11, Sections 11.5, 11.6 and 11.8
- Material of spring 2026: `doc/src/week15/Latexnotes/week15.tex` and `addition2week15.tex` (Fisher information, natural gradient, effective dimension, barren plateaus, physics-informed networks, the Poisson equation) and `doc/src/week14/LatexFiles/week14.tex` (the variational principle in time) in the course repository

## Files

| File | Content |
|---|---|
| `week15.tex` | Beamer slides, the source of everything else |
| `week15.pdf` | The compiled slides |
| `week15.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week15.tex`, never edited by hand |
| `figures/` | `qpinn.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week15 --execute
    cd week15 && pdflatex week15 && pdflatex week15
