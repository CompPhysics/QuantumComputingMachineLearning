# Week 7, Thursday March 4, 2027

**The pairing model with the VQE and the ADAPT-VQE**

First iteration (3 December 2026), extended the same day with hardware-efficient circuits, barren plateaus and the optimization with noisy shots. Weeks 5, 6 and 7 are dedicated to the VQE and its family of methods; the material enters the first midterm.

## Semester plan

Topics in `README.md` of the course repository (title *VQE for two-qubit systems and the Lipkin model*); the 2027 plan for this week is
the pairing model with the VQE and the ADAPT-VQE, with Section 3.7 of the lecture notes (from fermions to qubits).

## Sections of the slides

1. From fermions to qubits (Jordan-Wigner transformation)
2. The pairing model (Hamiltonian, pair operators, exact solutions for two and four levels)
3. The pairing model on qubits (one qubit per single-particle state against one qubit per level; the number of pairs and the sectors of the register)
4. Circuits which conserve the number of pairs (the pair-transfer gate and its circuit; the VQE for two levels)
5. Measurements on all qubits (three settings; the number of pairs shot by shot and post-selection)
6. The VQE and the ADAPT-VQE for four levels (pair excitations, pool of pair transfers, pairing strength)
7. Hardware-efficient circuits and barren plateaus (layers of R_y, R_z and CNOT gates for the Lipkin and the pairing model, penalty term
   for the number of pairs; variance of the gradient of random circuits for 2-8 qubits; remedies)
8. The VQE with noisy shots (stochastic gradient descent and SPSA with energies from shots, for the four pair excitations)
9. Summary and exercises (summary of weeks 5-7; three theoretical and four computational exercises, exercise session of March 4)

Parameters: xi = 1, g = 1 (lecture notes); exact energies -0.618034 (two levels, one pair) and 0.635548 (four levels, two pairs).

## Material

- Lecture notes: Sections 3.3.2, 3.6.3, 3.7 (3.7.2 and 3.7.4), 3.8.3-3.8.5; chapter 6, Sections 6.3.2, 6.4.1, 6.5.2-6.5.4, 6.7.1-6.7.2 and 6.8; Appendix A.6
- Material of spring 2026: `doc/src/week8/Latexfiles/pairing.tex`, `doc/src/week8/week8notebook.do.txt` and `doc/src/week8/programs/vqepairing.py`
  in the course repository
- Not included: quantum Fourier transforms, quantum phase estimation and the HHL algorithm (weeks 8, 9 and 10)

## Files

| File | Content |
|---|---|
| `week7.tex` | Beamer slides, the source of everything else |
| `week7.pdf` | The compiled slides |
| `week7.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week7.tex`, never edited by hand |
| `figures/` | `pairing.png`, `barren.png` and `noisy.png` (made by the code of the notebook) and the circuit drawings rendered for the notebook |

The code is NumPy only. The last two code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week7 --execute
    cd week7 && pdflatex week7 && pdflatex week7
