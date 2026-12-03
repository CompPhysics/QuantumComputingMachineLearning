# Week 4, Thursday February 11, 2027

**Quantum gates, circuits and Hamiltonians as Pauli strings**

## Semester plan and what was changed

Topics in `README.md` of the course repository (title *Entanglement and entropies*):

- Reminder from last week on entanglement, density matrices and entropies
- One-qubit and two-qubit gates, background and realizations
- Simple Hamiltonian systems and getting started with the first project
- *Reading recommendation*: For the discussion of one-qubit, two-qubit and other gates, sections 2.6-2.11 and 3.1-3.4 of Hundt's book Quantum Computing for Programmers, contain most of the relevant information.

The week was remodeled with respect to spring 2026:

- taken out: the interaction, Heisenberg and Schrödinger pictures, the time-evolution operator, time ordering and adiabatic switching
  (slides 14-36 of `week4.do.txt`), and the spin in a magnetic field with its time evolution (slides 37-42);
- new: how a Hamiltonian matrix is rewritten as a sum of Pauli strings, the basic steps, with a 2x2 matrix (one qubit) and a 4x4 matrix (two qubits);
- the variational quantum eigensolver is not part of this week; it is the topic of weeks 5, 6 and 7.

## Sections of the slides

1. Reminder from last week
2. The Schmidt decomposition
3. One-qubit gates
4. Two-qubit gates and circuits
5. From a Hamiltonian matrix to Pauli strings
6. Summary and exercises (four theoretical and two computational exercises, exercise session of February 11)

## Material

- Lecture notes: Sections 2.6.4 (Schmidt decomposition), 2.7 and 2.8 (gates and circuits), 2.10 (a first Hamiltonian), 3.7.1 (Pauli strings and
  Pauli sums) and Appendix A.5.1-A.5.3 (from a matrix to Pauli strings)
- Material of spring 2026: `doc/src/week4/week4.do.txt` and slides 11 and 57-59 of `doc/src/week5/week5.do.txt` in the course repository

## Files

| File | Content |
|---|---|
| `week4.tex` | Beamer slides, the source of everything else |
| `week4.pdf` | The compiled slides |
| `week4.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week4.tex`, never edited by hand |
| `figures/` | `spectra.png` (made by the code of the notebook) and the circuit drawing rendered for the notebook |

The code is NumPy only.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week4 --execute
    cd week4 && pdflatex week4 && pdflatex week4
