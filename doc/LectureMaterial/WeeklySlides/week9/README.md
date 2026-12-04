# Week 9, Thursday March 18, 2027

**Quantum phase estimation with the Lipkin and pairing models**

First iteration (4 December 2026). Weeks 8 to 11 cover quantum Fourier transforms, quantum phase estimation and the HHL algorithm.

## Semester plan

The 2027 plan for this week is quantum phase estimation (QPE) and its application to the Lipkin and pairing models of weeks 6 and 7, compared with the VQE and the ADAPT-VQE.

## Sections of the slides

1. The phase estimation problem (phase kickback, the Hadamard test, powers of U)
2. The circuit of quantum phase estimation (outcome distribution, superpositions of eigenstates, phase estimation as a measurement; our own implementation)
3. From phases to energies (U = exp(-iHt), t = 0.9 pi / Lambda, signed reading, the grid, the cost of a digit)
4. The Lipkin model with phase estimation (N = 2 and 4, from the reference state and from the exact ground state)
5. The pairing model with phase estimation (four levels; the number of pairs is selected by the input state; shots; comparison with the VQE)
6. Summary and exercises (three theoretical and two computational exercises, exercise session of March 18; deadline of project 1)

Numbers: Lipkin N = 4 from |0000>: weights 0.9358 (E0 = -4.212877), 0.0640, 0.0003; m = 8: E = -4.21875 with P = 0.897. Pairing, four levels, from |1100>: weight 0.8676 on E0 = 0.635548; m = 8: E = 0.646701 with P = 0.804.

## Material

- Lecture notes: Chapter 5, Sections 5.3, 5.4 and 5.6 (5.6.1, 5.6.3); Sections 3.3.1, 3.3.2, 3.7.4 and 6.7.3
- Material of spring 2026: `doc/src/week11/Latexfiles/week11.tex` (QPE part) and `doc/src/week9/Latexfiles/qpe.tex` in the course repository

## Files

| File | Content |
|---|---|
| `week9.tex` | Beamer slides, the source of everything else |
| `week9.pdf` | The compiled slides |
| `week9.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week9.tex`, never edited by hand |
| `figures/` | `qpe.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week9 --execute
    cd week9 && pdflatex week9 && pdflatex week9
