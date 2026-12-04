# Week 11, Thursday April 8, 2027

**The HHL algorithm and the Poisson equation**

First iteration (4 December 2026). Weeks 8 to 11 cover quantum Fourier transforms, quantum phase estimation and the HHL algorithm.

## Semester plan

The 2027 plan for this week is the HHL algorithm in full and its application to the Poisson equation.

## Sections of the slides

1. The circuit of the HHL algorithm (phase estimation, rotation, inverse phase estimation, measurement; our own implementation; the 2x2 example through the circuit)
2. When the eigenvalues do not fit the clock (more clock qubits; the sine window)
3. The condition number, the cost and the fine print
4. The Poisson equation (discretization, four grid points on two qubits, two right-hand sides, what can be read out, what the example teaches)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of April 8)

Numbers: Poisson equation with N = 4 (eigenvalues 9.549, 34.549, 65.451, 90.451, kappa = 9.47), sine window, t = 0.9 pi / lambda_max, C = 0.9 lambda_min: f = sin(pi x): p = 0.345, 0.726, 0.810, 0.810 and errors 4.4e-2, 9.3e-3, 1.8e-4, 7.6e-6 for m = 4, 6, 8, 10 (the table of the lecture notes); f = 1: p = 0.327, 0.688, 0.769, 0.768 and errors 5.4e-2, 1.2e-2, 2.2e-4, 9.4e-6.

## Material

- Lecture notes: Chapter 5, Section 5.7 (5.7.1-5.7.6); Appendix B.2 and B.3
- Material of spring 2026: `doc/src/week12/Latexfiles/week12.tex` (HHL part), `doc/src/week11/Latexfiles` and `doc/src/week11/prograns/hhl_poisson.py` in the course repository

## Files

| File | Content |
|---|---|
| `week11.tex` | Beamer slides, the source of everything else |
| `week11.pdf` | The compiled slides |
| `week11.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week11.tex`, never edited by hand |
| `figures/` | `poisson.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week11 --execute
    cd week11 && pdflatex week11 && pdflatex week11
