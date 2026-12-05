# Week 14, Thursday April 29, 2027

**Quantum machine learning and quantum neural networks**

First iteration (5 December 2026). Weeks 14 to 17 are on quantum neural networks and Boltzmann machines.

## Semester plan

The 2027 plan for this week is the basics of quantum machine learning and quantum neural networks, with their links to the VQE and the QAOA. Weeks 14 to 17 are on quantum neural networks (14, 15) and Boltzmann machines (16, 17).

## Sections of the slides

1. Machine learning with quantum circuits (what machine learning is, what quantum machine learning is, loading data: basis, angle and amplitude encoding, feature maps)
2. The quantum neural network (encoding, trainable layers with a CNOT ladder, observable, data re-uploading; what the circuit computes; the output as a Fourier series)
3. Training (loss and hybrid loop, the parameter-shift rule, shot noise against finite differences, Adam)
4. Regression and classification (a noisy cubic, two moons)
5. One family of variational models (VQE, QAOA and QNN; three structures behind the methods of the course; checks with Qiskit and the QDK)
6. Summary and exercises (three theoretical and two computational exercises, exercise session of April 29)

Numbers: regression of the noisy cubic with two qubits, train/test MSE 7.67/9.07 (L = 1), 0.055/0.061 (L = 2), 0.029/0.024 (L = 4), noise floor 0.0225 (Table 11.4 of the lecture notes, reproduced). Two moons: accuracy 0.84/0.93 (L = 1) and 1.00/1.00 (L = 3). Shift rule with 1000 shots: standard deviation 0.022, finite difference with h = 0.01: 0.227.

## Material

- Lecture notes: Chapter 8 (Sections 8.2, 8.3, 8.6, 8.8); chapter 11, Sections 11.1-11.4 and 11.7.1-11.7.2; Appendix A.7
- Material of spring 2026: `doc/src/week14/LatexFiles/week14.tex` (what quantum machine learning is, the QNN as a variational state, circuits, the parameter-shift rule, classifier, relations between QNN, VQE and QAOA, the three structures) and `doc/src/week15/Latexnotes/week15.tex` (the input encodings) in the course repository

## Files

| File | Content |
|---|---|
| `week14.tex` | Beamer slides, the source of everything else |
| `week14.pdf` | The compiled slides |
| `week14.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week14.tex`, never edited by hand |
| `figures/` | `qnn.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week14 --execute
    cd week14 && pdflatex week14 && pdflatex week14
