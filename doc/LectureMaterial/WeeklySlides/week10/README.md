# Week 10, Thursday April 1, 2027

**Quantum phase estimation for model Hamiltonians and the HHL algorithm**

First iteration (4 December 2026). Weeks 8 to 11 cover quantum Fourier transforms, quantum phase estimation and the HHL algorithm.

## Semester plan

The 2027 plan for this week is the continuation of phase estimation for the Lipkin and pairing models (the controlled time evolution as a circuit), the Ising and Heisenberg models, and the start of the HHL algorithm.

## Sections of the slides

1. The controlled time evolution as a circuit (product formulas, controlled Pauli rotations with 2w CNOT gates, Trotter error and gate budget for the Lipkin and pairing models)
2. Phase estimation with one control qubit (iterative phase estimation with feedback)
3. The Ising and Heisenberg models (input states and their overlaps; results with eight phase qubits; what we take with us)
4. The HHL algorithm: the problem and the idea (the spectral idea, a first 2x2 example by hand and in the eigenbasis)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of April 1)

Numbers: first-order Trotter error of the energy, r = 1, 2, 4, 8: Lipkin 6.2e-2, 1.5e-2, 3.8e-3, 9.6e-4; pairing 3.3e-2, 7.9e-3, 2.0e-3, 4.9e-4. One run with m = 8, r = 4: 57 120 CNOT gates. Ising (n = 4, J = h = 1): E0 = -4.758770; Heisenberg (n = 4, J = 1): E0 = -1.616025, singlet pairs have weight 0.933. HHL example: A = [[1.5, 0.5], [0.5, 1.5]], b = (1, 0), success probability 0.625.

## Material

- Lecture notes: Chapter 5, Sections 5.3.3, 5.4.2, 5.6 (5.6.2, 5.6.3), 5.7.1 and 5.7.3; chapter 4, Sections 4.3 and 4.6; Section 3.8.1
- Material of spring 2026: `doc/src/week11/Latexfiles/week11.tex` and `doc/src/week12/Latexfiles/week12.tex` (HHL part) in the course repository

## Files

| File | Content |
|---|---|
| `week10.tex` | Beamer slides, the source of everything else |
| `week10.pdf` | The compiled slides |
| `week10.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week10.tex`, never edited by hand |
| `figures/` | `spins.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week10 --execute
    cd week10 && pdflatex week10 && pdflatex week10
