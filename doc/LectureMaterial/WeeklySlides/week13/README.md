# Week 13, Thursday April 22, 2027

**The QAOA with applications: a first encounter with quantum machine learning**

First iteration (5 December 2026). Weeks 12 and 13 are on the QAOA with applications.

## Semester plan

The 2027 plan for this week is the QAOA with applications (a portfolio of stocks, clustering of data) and the QAOA as a machine-learning model, as the first encounter with quantum machine learning.

## Sections of the slides

1. Gradients for the QAOA (why the two-term shift rule fails for shared angles; one shift per gate; code and comparison of three gradients)
2. Selecting a portfolio (Markowitz, the budget as a penalty, four stocks, results for one to four layers, the weakness of penalties)
3. Clustering: the QAOA meets data (machine learning in three lines, clustering as weighted MaxCut, eight points on eight qubits)
4. The QAOA as a machine-learning model (the general variational model, the training loop compared, combinatorial problems in machine learning and generative models, a physical register in a double quantum well, what to take from the QAOA)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of April 22)

Numbers: gradient of the six-vertex graph with two layers: 56 energies with one shift per gate, agreement with finite differences to 1e-9. Portfolio (AAPL, MSFT, AMZN, GOOG; lambda = 2, K = 2, A = 0.3; optimum MSFT + GOOG with cost 0.003): gap closed 0.70, 0.85, 0.90, 0.91, P(budget) 0.65, 0.95, 0.96, 0.91 and P(optimal) 0.11, 0.18, 0.24, 0.40 for p = 1, ..., 4 (40 starts, seed 2027). Clustering of eight points: ratio 0.703, 0.772, 0.941 and P(optimal partition) 0.103, 0.266, 0.581 for p = 1, 2, 3 (10 starts).

## Material

- Lecture notes: Chapter 10, Sections 10.5-10.9; chapter 8, Sections 8.1-8.6
- Material of spring 2026: `doc/src/week13/Latexfiles/week13.tex` (gradient methods, QAOA and quantum machine learning), `doc/src/week13/Latexfiles/Application` (double well), `doc/src/week13/programs` (finance notebooks) and `doc/src/week14/LatexFiles/week14.tex` (what quantum machine learning is, QAOA and its relation to QNN and VQE) in the course repository

## Files

| File | Content |
|---|---|
| `week13.tex` | Beamer slides, the source of everything else |
| `week13.pdf` | The compiled slides |
| `week13.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week13.tex`, never edited by hand |
| `figures/` | `portfolio.png`, `clustering.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week13 --execute
    cd week13 && pdflatex week13 && pdflatex week13
