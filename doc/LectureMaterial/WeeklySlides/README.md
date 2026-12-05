# Weekly slides and notebooks, FYS5419/9419, spring 2027

Teaching material for the weekly lectures of *Quantum Computing and Quantum Machine Learning*
(University of Oslo). One folder per teaching week, `week1` to `week17`, following the semester
plan in `README.md` of the course repository, <https://github.com/CompPhysics/QuantumComputingMachineLearning>.
Lectures are on Thursdays 10.15-12 and the exercise sessions on Thursdays 12.15-14; there are no
classes on March 25 (Easter break) and May 6 (Ascension Day). The deadline of the first project is
March 18 at midnight and that of the second project June 1 at midnight.

Every finished week holds

- `weekN.tex` and `weekN.pdf`: Beamer slides (16:9), in the style of the slides of weeks 15-17 of
  spring 2026 (preamble of `doc/src/week17/week17.tex`);
- `weekN.ipynb`: a Jupyter notebook with the same sections, text and code as the slides, executed;
- `figures/`: figures produced by the code and the circuit drawings rendered for the notebook.

The slides draw on the 2026 material of the course (`doc/src/weekN`) and on these lecture notes:
chapters, programs (`../BookPrograms`) and notebooks (`../Notebooks`).

## Schedule

| Week | Thursday | Topic | Lecture notes | Status |
|---|---|---|---|---|
| [1](week1/) | January 21 | Overview of first week, Basic Notions of Quantum Mechanics | Chapter 1; Sections 2.1 and 2.2.1-2.2.5; Appendix A.2-A.4; Appendix B.2 | slides and notebook |
| [2](week2/) | January 28 | Composite Systems and Tensor Products | Sections 2.2.6, 2.3, 2.4, 2.5.1 and 2.6.1-2.6.3 | slides and notebook |
| [3](week3/) | February 4 | Density matrices and Measurements | Sections 2.5.1-2.5.2, 2.6.1-2.6.3 and 2.6.5 | slides and notebook |
| [4](week4/) | February 11 | Quantum gates, circuits and Hamiltonians as Pauli strings (semester plan: Entanglement and entropies) | Sections 2.6.4 (Schmidt decomposition), 2.7-2.8 (gates and circuits), 2.10 (a first Hamiltonian) and 3.7.1 (Pauli strings and Pauli sums); Appendix A.5.1-A.5.3 (the 2x2 and 4x4 matrices as Pauli strings) | slides and notebook |
| [5](week5/) | February 18 | The variational quantum eigensolver: measurements on all qubits, the parameter-shift rule, the 2x2 and 4x4 matrices | Chapter 6, Sections 6.1-6.3, 6.4 (6.4.1 shot noise, 6.4.2 why single-qubit statistics do not determine the energy), 6.5.1, 6.5.3 and 6.6; Section 3.8.4; Appendix A.5 | slides and notebook (first iteration) |
| [6](week6/) | February 25 | The Lipkin model with the VQE and the ADAPT-VQE | Sections 3.3.1 and 3.5.4 (Lipkin model), 3.7.4 (qubit form), 3.8.1 (exponentials of Pauli strings) and 3.8.4; chapter 6, Sections 6.3, 6.4, 6.5.3, 6.7.1-6.7.2 and 6.8 (ADAPT-VQE) | slides and notebook (first iteration) |
| [7](week7/) | March 4 | The pairing model with the VQE and the ADAPT-VQE; hardware-efficient circuits, barren plateaus and noisy shots | Sections 3.3.2 (pairing model), 3.6.3, 3.7 (from fermions to qubits: Jordan-Wigner transformation 3.7.2, qubit forms 3.7.4) and 3.8.3-3.8.5; chapter 6, Sections 6.3.2 (hardware-efficient ansatz), 6.4.1, 6.5.2-6.5.4 (shift rules, optimizers, barren plateaus), 6.7.1-6.7.2 and 6.8; Appendix A.6 | slides and notebook (first iteration) |
| [8](week8/) | March 11 | Quantum Fourier transforms | Chapter 5, Sections 5.1 and 5.2 | slides and notebook (first iteration) |
| [9](week9/) | March 18 | Quantum phase estimation with the Lipkin and pairing models | Chapter 5, Sections 5.3, 5.4 and 5.6; Sections 3.3.1, 3.3.2, 3.7.4 and 6.7.3 | slides and notebook (first iteration) |
| [10](week10/) | April 1 | Phase estimation continued (circuits for the time evolution, Ising and Heisenberg models) and the start of the HHL algorithm | Chapter 5, Sections 5.3.3, 5.4.2, 5.6, 5.7.1 and 5.7.3; chapter 4, Sections 4.3 and 4.6 | slides and notebook (first iteration) |
| [11](week11/) | April 8 | The HHL algorithm and the Poisson equation | Chapter 5, Section 5.7; Appendix B.2-B.3 | slides and notebook (first iteration) |
| [12](week12/) | April 15 | The quantum approximate optimization algorithm (QAOA) | Chapter 10, Sections 10.1-10.4; Section 6.9 | slides and notebook (first iteration) |
| [13](week13/) | April 22 | The QAOA with applications (portfolio, clustering) and the QAOA as a machine-learning model: first encounter with quantum machine learning | Chapter 10, Sections 10.5-10.9; chapter 8, Sections 8.1-8.6 | slides and notebook (first iteration) |
| [14](week14/) | April 29 | Quantum machine learning and quantum neural networks: encodings, the model, its Fourier series, the parameter-shift rule, regression and classification | Chapter 8; chapter 11, Sections 11.1-11.4 and 11.7; Appendix A.7 | slides and notebook (first iteration) |
| [15](week15/) | May 13 | Quantum neural networks: the quantum Fisher information and the natural gradient, barren plateaus, physics-informed networks and the Poisson equation | Chapter 11, Sections 11.5, 11.6 and 11.8 | slides and notebook (first iteration) |
| [16](week16/) | May 20 | From quantum neural networks to generative models: likelihood and Fisher information, Boltzmann machines, the quantum Boltzmann machine, learning a Hamiltonian | Chapter 12, Sections 12.1, 12.2, 12.3.1 and 12.5 | slides and notebook (first iteration) |
| [17](week17/) | May 27 | Quantum Boltzmann machines for classical data, Gibbs states on a quantum computer, summary of the course and perspectives, work on project 2 | Chapter 12, Sections 12.3, 12.4, 12.6 and 12.7; chapter 14 | slides and notebook (first iteration) |

Plan of 3 December 2026: week 4 ends with the Pauli decomposition of a 2x2 and a 4x4 Hamiltonian matrix (the interaction picture and the time evolution of the 2026 slides are taken out). Weeks 5, 6 and 7 are dedicated to the VQE and its family of methods, with the ADAPT-VQE: the two matrices in week 5, the Lipkin model in week 6 and the pairing model in week 7; this material enters the first midterm. Quantum Fourier transforms, quantum phase estimation and the HHL algorithm follow in weeks 8, 9 and 10. The rows of weeks 11-17 still show the semester plan of the course repository and their mapping to the lecture notes is a first proposal; the topics of weeks 11 and 12 (QPE and HHL in the semester plan) are free after the change.

Plan of 4 December 2026: weeks 8 to 11 cover quantum Fourier transforms (week 8), quantum phase estimation with the Lipkin and pairing models (week 9), phase estimation continued with circuits for the time evolution and with the Ising and Heisenberg models, and the start of the HHL algorithm (week 10), and the HHL algorithm with the Poisson equation (week 11). Weeks 12 and 13 are on the QAOA, and the second lecture of week 13 starts quantum machine learning; weeks 14 to 17 as in the semester plan.

Plan of 5 December 2026: weeks 12 and 13 focus on the QAOA with applications, as the first encounter with quantum machine learning: the algorithm and MaxCut in week 12, gradients, the selection of a portfolio, clustering and the QAOA as a machine-learning model in week 13. Quantum neural networks follow in week 14.

Plan of 5 December 2026 (weeks 14 to 17): quantum neural networks in weeks 14 (the model and its training) and 15 (geometry, barren plateaus, differential equations), Boltzmann machines in weeks 16 (classical and quantum, learning a Hamiltonian) and 17 (classical data, Gibbs states on a quantum computer), and the summary of the course at the end of week 17. More material may be added later.

## Building

    python3 beamer_to_notebook.py week1 --execute      # week1/week1.ipynb from week1/week1.tex, and run it
    cd week1 && pdflatex week1 && pdflatex week1        # the slides

Run the notebook first when the slides include a figure that its code produces (the Bloch sphere
of week 2, the entropies of week 3, the spectra of weeks 4 and 5, the figures of weeks 6 and 7). The slides need `beamer`, `quantikz`, `physics`, `braket` and `listings`; the notebooks
need NumPy and matplotlib; Qiskit and the QDK only for the cells that say so, which print an
installation hint when the package is missing.

## Conventions

- The Beamer file is the source. `beamer_to_notebook.py` turns sections into `##` headings, frames
  into `###` headings, the text into Markdown and every Python listing into a code cell, so slides
  and notebook cannot drift apart. Its docstring lists what the slides may contain.
- Code is written from scratch with NumPy first; a library (Qiskit, PennyLane) comes second and in
  cells that still run when it is not installed. Listings stay below 93 characters per line and
  about 24 lines, and every code frame checks its own results with assertions.
- Frame order: title, outline, plans for the week (lecture and exercise session), readings, the
  sections of the lecture, summary, exercises, references. The date is the Thursday of the week.
- Exercises follow up the lecture and belong to the exercise session of the same day. Every week
  mixes theoretical and computational exercises that reflect that lecture; each title says which
  kind it is. The computational exercises are solved with the students' own code, without Qiskit
  or the QDK; these are used to check the own code (week 1 has the installation and first steps,
  taken from Appendix A of the lecture notes).
- Qubit order: the leftmost qubit of a ket is the most significant bit, as in the lecture notes.
- No links to recordings or handwritten notes of earlier years; these are added when the 2027
  ones exist.
