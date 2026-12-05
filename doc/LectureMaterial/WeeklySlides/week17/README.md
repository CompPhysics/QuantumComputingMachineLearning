# Week 17, Thursday May 27, 2027

**Quantum Boltzmann machines, Gibbs states and the summary of the course**

First iteration (5 December 2026). Weeks 14 to 17 are on quantum neural networks and Boltzmann machines.

## Semester plan

The 2027 plan for this week is quantum Boltzmann machines continued, the summary of the course and work on project 2.

## Sections of the slides

1. Classical data in a quantum Boltzmann machine (hidden qubits, the exact gradient from Duhamel's formula, the clamped-state bound, training on bars and stripes)
2. Gibbs states on a quantum computer (the free-energy principle, the thermofield double, the variational quantum thermalizer; quantum neural networks and quantum Boltzmann machines compared; checks with Qiskit and the QDK)
3. Summary of the course and perspectives (structure, road maps of the 17 weeks, what we have done, where the difficulty went, perspectives for algorithms, applications, machine learning and hardware, the second project)
4. Exercises (two theoretical and two computational exercises; the exercise session of May 27 is first of all for the second project)

Numbers: bars and stripes with four visible and three hidden qubits, KL after 200 Adam steps 0.0070 (no transverse fields), 0.0067 (exact gradient), 0.0079 (bound gradient), with all transverse couplings driven to zero. Variational quantum thermalizer for the Ising chain of three qubits: excess free energy 0.256 and 0.088 (beta = 1, one and two layers), 0.051 and 0.023 (beta = 3).

## Material

- Lecture notes: Chapter 12, Sections 12.3, 12.4, 12.6 and 12.7; chapter 14
- Material of spring 2026: `doc/src/week17/week17.tex` (quantum Boltzmann machines: gradient, Gibbs-state preparation, thermofield double, variational quantum Boltzmann machine, connections) and `doc/src/week17/LatexFiles/summary.tex` (summary of the course and perspectives) in the course repository

## Files

| File | Content |
|---|---|
| `week17.tex` | Beamer slides, the source of everything else |
| `week17.pdf` | The compiled slides |
| `week17.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week17.tex`, never edited by hand |
| `figures/` | `qbm.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week17 --execute
    cd week17 && pdflatex week17 && pdflatex week17
