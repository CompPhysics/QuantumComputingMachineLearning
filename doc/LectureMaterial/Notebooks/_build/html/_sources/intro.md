# Quantum Computing and Quantum Machine Learning

*Morten Hjorth-Jensen*

*Lecture notes for FYS5419/9419, University of Oslo*

Start with [Chapter 1](chapter1/chapter1). Measure a pair of spins,
use the same observations to estimate an energy and to make a decision,
then test the assumptions behind both answers in [Chapter 15](chapter15/chapter15).
The notebooks combine the text of the lectures with runnable experiments
and stored results. The printed notes give the derivations and citations.

## How the notes are organised

Part I follows four Hamiltonians from their classical solution through circuit
simulation, phase estimation, variational calculations and spectral filtering.
Choose one of the independent Chapter 7 laboratories to compare six energy
estimators under finite sampling. Each includes its own instructions.

- [Pairing](chapter7/pairing_comparison) separates training from final readout.
- [Lipkin](chapter7/lipkin_comparison) explores symmetry and time discretization.
- [Heisenberg](chapter7/heisenberg_comparison) joins two spin dimers into a ring.
- [Hubbard](chapter7/hubbard_comparison) repeats the growth experiment with fermions.

Part II considers data encoding, kernels, optimization, neural networks,
autoencoders, thermal states and feedback. Compare the observations available to each
method before comparing its score.

| Chapter | Topic | Notebook |
|---|---|---|
| 1 | Introduction and motivation: the many-body problem and the learning problem, the history from Feynman's idea to quantum machine learning, the resource questions, the roadmap and the conventions | [chapter 1](chapter1/chapter1) |
| 2 | Fundamentals of quantum computation: Dirac notation, qubits and the Bloch sphere, measurements, density matrices, entanglement, gates, circuits and simple protocols | [chapter 2](chapter2/chapter2) |
| 3 | Quantum many-body physics primer: second quantization, the four model Hamiltonians, full configuration interaction, Hartree-Fock, coupled cluster and unitary coupled cluster; the Jordan-Wigner transformation, qubit encodings, Pauli rotations, Trotter steps, measuring a Pauli sum and a first variational circuit | [chapter 3](chapter3/chapter3) |
| 4 | Hamiltonian simulation and time evolution: the Schrödinger, Heisenberg and interaction pictures, the Dyson series and adiabatic switching, product formulas of first, second and higher order and their commutator bounds, the effective Hamiltonian of a Trotter step, quenches of the Ising and Heisenberg chains, Trotter steps as circuits and their gate counts, energies from a time series, adiabatic state preparation, imaginary-time evolution, the Magnus expansion with integrators of fourth order and their gate counts for driven pairing and Lipkin models, methods beyond product formulas | [chapter 4](chapter4/chapter4) |
| 5 | Quantum Fourier transform and phase estimation: QFT, QPE and its iterative form, energies of the model Hamiltonians, Trotter and trial-state errors, the HHL linear-system algorithm | [chapter 5](chapter5/chapter5) |
| 6 | Variational quantum algorithms: VQE, ansätze, measuring the energy, parameter-shift gradients, barren plateaus, the model Hamiltonians, ADAPT-VQE, a first treatment of QAOA | [chapter 6](chapter6/chapter6) |
| 7 | Eigenstate preparation: resolution refinement along a path of model spaces, the rodeo algorithm, the pairing model from coarse to fine, comparison with phase estimation and VQE, a finite-shot comparison of six estimates of each model energy, other models, nucleation of a lattice from a solved seed, Trotterized filters and gate budgets | [chapter 7](chapter7/chapter7) |
| 8 | Introduction to quantum machine learning: what QML is, why quantum, the challenges, variational circuits reconsidered, the relation to Part I, data encodings | [chapter 8](chapter8/chapter8) |
| 9 | Quantum support vector machines: SVM theory, kernels, quantum feature maps and kernels, kernel estimation, QSVM, kernel-target alignment | [chapter 9](chapter9/chapter9) |
| 10 | The quantum approximate optimization algorithm: QUBO and Ising, the circuit, gradients, a double-quantum-dot register, portfolio selection, clustering | [chapter 10](chapter10/chapter10) |
| 11 | Quantum neural networks: the model and its Fourier series, shift rules, quantum Fisher information and the natural gradient, barren plateaus, regression and classification, physics-informed QNNs for differential equations | [chapter 11](chapter11/chapter11) |
| 12 | Classical and quantum autoencoders: principal component analysis and nonlinear networks, the trash-qubit cost and its lower bound, training with exact gradients and with finite shots, ground states of the Lipkin model, the relation to DMRG and matrix product states, a latent Hamiltonian | [chapter 12](chapter12/chapter12) |
| 13 | Quantum Boltzmann machines: energy-based models and the RBM, contrastive divergence, the QBM and its gradient, classical versus quantum data, Hamiltonian learning, the free-energy principle and the variational quantum thermalizer | [chapter 13](chapter13/chapter13) |
| 14 | Qubit control with feedback, exact planning, Q-learning and a measured policy with a classical equivalent | [chapter 14](chapter14/chapter14) |
| 15 | Summary and perspectives: what the two parts have shown, the reassessment of variational circuits, a priority list, hardware, alternatives to the gate model, a test for preparation bias and a final project | [chapter 15](chapter15/chapter15) |
| A | Quantum computing tools and tutorials: the examples of the notes in Qiskit and in the QDK (Q#), the quantum neural network of chapter 11 in Qiskit, Q# and PennyLane, running on quantum computers, other software | [appendix A](appendixA/appendix1) |
| B | Mathematical background: norms and the condition number, linear systems (LU, conjugate gradients), the Hermitian eigenvalue problem, Householder and Lanczos, the singular value decomposition and the generalized eigenvalue problem of noisy subspace methods | [appendix B](appendixB/appendix2) |

Citations appear in the text as bracketed keys such as [Havlicek2019]; the
[reference list](references) is labelled by the same keys.

## Running the code

Keep `Notebooks`, `BookPrograms` and `BookFigures` together. From the folder
containing all three, open a terminal in a fresh Python environment and run

```bash
python3 -m pip install "numpy>=1.22" "matplotlib>=3.6" jupyterlab
python3 -m jupyterlab Notebooks/chapter1/chapter1.ipynb
```

For the published course repository the corresponding folder is
[`doc/LectureMaterial/`](https://github.com/CompPhysics/QuantumComputingMachineLearning/tree/gh-pages/doc/LectureMaterial).
Use a fresh kernel per chapter and run the cells in order. A complete pass
through Chapter 7 can take several minutes. The shorter laboratories run
independently of that chapter notebook. The scripts regenerate figures in
`BookFigures`. Optional framework comparisons require their own packages.

Use a separate environment for Appendix A. Install JupyterLab and the
packages in `BookPrograms/appendixA/requirements.txt`. The local examples
include simulator runs and dry runs of the hardware workflows. Cells that
need accounts are displayed as examples. Appendix B uses the core environment.

The HTML pages display the outputs stored with the notebooks.
