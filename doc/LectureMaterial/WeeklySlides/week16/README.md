# Week 16, Thursday May 20, 2027

**From quantum neural networks to generative models: Boltzmann machines**

First iteration (5 December 2026). Weeks 14 to 17 are on quantum neural networks and Boltzmann machines.

## Semester plan

The 2027 plan for this week is the step from quantum neural networks to generative models: Boltzmann machines, classical and quantum.

## Sections of the slides

1. From prediction to generation (generative models, the Kullback-Leibler divergence and the likelihood, the score function and the Fisher information, the link to stochastic reconfiguration, energy-based models)
2. Boltzmann machines (hidden units, the restricted Boltzmann machine, Gibbs sampling and contrastive divergence)
3. The quantum Boltzmann machine (a Hamiltonian with transverse fields and its Gibbs state, the classical limit)
4. Quantum data: learning a Hamiltonian (relative entropy, exact gradient, eight couplings recovered; a Born-machine circuit for the checks with Qiskit and the QDK)
5. Summary and exercises (three theoretical and two computational exercises, exercise session of May 20)

Numbers: KL divergence after 3000 steps with the exact gradient, CD-1 and CD-10: 0.0044, 0.049, 0.0067 (two bits which agree) and 0.021, 0.092, 0.054 (bars and stripes). Hamiltonian learning for three qubits and eight operators: relative entropy from 0.96 to 1e-15, couplings to 5e-10.

## Material

- Lecture notes: Chapter 12, Sections 12.1, 12.2, 12.3.1 and 12.5
- Material of spring 2026: `doc/src/week16/LatexNotes/week16.tex` (from discriminative to generative models, the restricted Boltzmann machine, the quantum Boltzmann machine, its Hamiltonian, training objective, many-body physics) and `doc/src/week16/LatexNotes/fisherinfo.tex` (the logarithm of the likelihood, the score function, the Fisher information, natural gradient and stochastic reconfiguration) in the course repository

## Files

| File | Content |
|---|---|
| `week16.tex` | Beamer slides, the source of everything else |
| `week16.pdf` | The compiled slides |
| `week16.ipynb` | Notebook with the same sections and the code of the slides, executed. Generated from `week16.tex`, never edited by hand |
| `figures/` | `boltzmann.png` (made by the code of the notebook) and the drawings rendered for the notebook |

The code is NumPy only. The last code cells check the results with Qiskit and with the QDK and print an installation hint
when the package is missing.

Rebuild from the folder `WeeklySlides`:

    python3 beamer_to_notebook.py week16 --execute
    cd week16 && pdflatex week16 && pdflatex week16
