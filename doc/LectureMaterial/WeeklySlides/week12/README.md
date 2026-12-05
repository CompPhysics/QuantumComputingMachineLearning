# Week 12, Thursday April 15, 2027

**The quantum approximate optimization algorithm (QAOA)**

First iteration (5 December 2026). Weeks 12 and 13 are on the QAOA with applications.

## Semester plan

The 2027 plan for this week is the quantum approximate optimization algorithm, the first of two weeks on the QAOA with applications, which are also the first encounter with quantum machine learning.

## Sections of the slides

1. Combinatorial optimization and QUBO (QUBO to Ising model to cost Hamiltonian; MaxCut; our own code)
2. The algorithm (variational principle for a diagonal cost Hamiltonian, mixer and phase separator, the adiabatic origin, the gates of one layer, the QAOA state in code)
3. One layer by hand (one edge solved exactly, the ring with ratio 3/4, locality and the light cone)
4. Optimization, landscape and performance (BFGS with random starts and a warm start, the ring and a six-vertex graph, the number of local minima, limitations, QAOA compared with the VQE)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of April 15)

Numbers (those of chapter 10 of the lecture notes): ring C4: E = -3 (ratio 0.75, P(optimal) = 0.531) for p = 1, exact for p = 2. Six-vertex graph (ring with chords (0,2), (1,4), maximum cut 7 of 8): E = -5.469, -6.150, -6.455, -6.680, ratio 0.781, 0.879, 0.922, 0.954 and P(optimal) = 0.187, 0.364, 0.542, 0.768 for p = 1, ..., 4 (best of 30 random starts, seed 2027, and the warm start). Sixty random starts end in 3, 14 and 35 different minima for p = 1, 2, 3.

## Material

- Lecture notes: Chapter 10, Sections 10.1-10.4; Section 6.9; Section 4.8
- Material of spring 2026: `doc/src/week13/Latexfiles/week13.tex` (QUBO, Ising, MaxCut, QAOA definition, adiabatic origin, circuits, the analytic solution for one layer, performance, the Python implementation) and `doc/src/week14/LatexFiles/week14.tex` (the QAOA frames) in the course repository

## Files

| File | Content |
|---|---|
| `week12.tex` | Beamer slides, the source of everything else |
| `week12.pdf` | The compiled slides |
| `week12.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week12.tex`, never edited by hand |
| `figures/` | `qaoa.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week12 --execute
    cd week12 && pdflatex week12 && pdflatex week12
