# Week 8, Thursday March 11, 2027

**Quantum Fourier transforms**

First iteration (4 December 2026). Weeks 8 to 11 cover quantum Fourier transforms, quantum phase estimation and the HHL algorithm.

## Semester plan

The 2027 plan for this week is quantum Fourier transforms, as the first of four weeks (8-11) on the Fourier transform, quantum phase estimation and the HHL algorithm.

## Sections of the slides

1. Why Fourier transforms on a quantum computer (what the speed-up means and what it does not)
2. Reminder: the discrete Fourier transform (the unitary Fourier matrix, periods and shifts)
3. The quantum Fourier transform (definition, binary fractions, the product form)
4. The circuit (Hadamard gates, controlled phase gates R_k, SWAP gates; cost; our own implementation gate by gate)
5. What the QFT does to a state (periods; the phase state and its readout with the inverse QFT)
6. The approximate QFT and what the QFT does not do
7. Summary and exercises (three theoretical and two computational exercises, exercise session of March 11; work on project 1)

Numbers: phase 0.3 with five qubits gives the outcome 10 with probability 0.5731; worst case 0.4056 (bound 4/pi^2 = 0.4053); approximate QFT with n = 10, d = 7: 39 of 45 controlled phase gates, error 0.104.

## Material

- Lecture notes: Chapter 5, Sections 5.1 and 5.2; Section 2.7
- Material of spring 2026: `doc/src/week9/week9.do.txt` and `doc/src/week10/week10.do.txt` (the long reminder on Fourier series of the 2026 slides is condensed to three slides) in the course repository

## Files

| File | Content |
|---|---|
| `week8.tex` | Beamer slides, the source of everything else |
| `week8.pdf` | The compiled slides |
| `week8.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week8.tex`, never edited by hand |
| `figures/` | `qft.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week8 --execute
    cd week8 && pdflatex week8 && pdflatex week8
