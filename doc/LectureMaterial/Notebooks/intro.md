# Quantum Computing and Quantum Machine Learning

*Morten Hjorth-Jensen*

*Lecture notes for FYS5419/9419, University of Oslo*

Start with [Chapter 1](chapter1/chapter1). Measure a pair of spins,
use the same observations to estimate an energy and to make a decision,
then test the assumptions behind both answers in [Chapter 15](chapter15/chapter15).
The notebooks combine the text of the lectures with runnable experiments
and stored results. The printed notes give the derivations and citations.

## Semester projects

How accurate must a ground state be before we can learn from it? Choose one
of four projects and follow the same system through both halves of the course.

| Worked notebook | Quantity to predict | Question to investigate |
| --- | --- | --- |
| [Lipkin](lipkin_project/lipkin_project) | Promoted fraction | Can a lower training loss conceal larger preparation errors? |
| [Pairing](semester_project/pairing_project) | Fraction of pairs above the Fermi surface | How many latent directions capture pair transfer? |
| [Heisenberg](semester_project/heisenberg_project) | Fraction of antiparallel bonds | How much can a local measurement reveal about the full state? |
| [Hubbard](semester_project/hubbard_project) | Normalized double occupancy | Can stable energy hide missing charge fluctuations? |

Download the {download}`four-project student package <../SemesterProjects/FYS5419_projects.zip>`
with clean notebooks, programs and both handouts. Extract the full folder before
starting Jupyter. Read the {download}`guide to the three new models <../SemesterProjects/Three_models.pdf>`
or the {download}`Lipkin guide <../LipkinProject/Lipkin_project.pdf>`.
The {download}`Lipkin-only package <../LipkinProject/Lipkin_project.zip>` is also available.

1. **Prepare the states.** Check your Hamiltonian and observable independently.
   Save the exact and DMRG training inputs, compare variational energies and
   revisit those inputs for time evolution and spectroscopy.
2. **Learn from the states.** Reopen the saved inputs. Predict the observable
   and train a common encoder. Compare with direct measurement. Choose models
   on validation couplings before testing interpolation, an omitted interval
   and extrapolation separately.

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

## From a spin chain to an autoencoder

Start with Exercise 1-4 and the Schmidt decomposition in [Section 2.6](chapter2/chapter2).
The answer depends on which two systems you separate. The laboratories
below follow that question through the four models. For the semester
project, follow the Lipkin examples and keep a record of the couplings.

| Reading | Laboratory | Check before moving on |
|---|---|---|
| 3.9 | [DMRG and matrix product states](chapter3/dmrg_mps) | Compare a single cut with a full compression pass and a variational sweep. Explain the three losses in Exercise 3-19. |
| 3.10 | [Matrix product operators and circuits](chapter3/mpo_circuits) | Select an orbital ordering for a specified connectivity. Does the same ordering minimize the operator rank? |
| 4.12 | [TEBD and circuits](chapter4/tebd_circuits) | Vary the time step and bond dimension independently. Compare a local spin with a conserved quantity. |
| 5.6.4 | [Phase estimation with MPS inputs](chapter5/mps_qpe) | Report the input ground weight, probability of the clock outcome and conditional fidelity. |
| 6.7.4 | [DMRG and VQE](chapter6/mps_vqe) | Compare a classical sweep with a variational layer. Include the cost of loading each input. |
| 7.7.8 | [DMRG and rodeo](chapter7/mps_rodeo) | Specify who supplies the resonance energy. Count every restart when pricing one accepted copy. |
| 12.7 and 15.2.2 | [Autoencoders](chapter12/chapter12) and [the final experiment](chapter15/dmrg_autoencoder) | Fit an encoder on approximate Lipkin states. Evaluate it on exact states at the same couplings, then on new couplings. |

In Chapter 12 the symbol $\chi$ denotes the coupling. The bond cap is
$D$. For the comparison with Section 3.9.8 use **eight** doublets,
$\varepsilon=1$, $W=0$ and $V=-\chi/7$. Use the full eight-qubit
representation for a cut through the physical system. The three-qubit
encoding of the symmetric sector has different cuts.

## Chapters and appendices

| Chapter | Topic | Notebook |
|---|---|---|
| 1 | Two spins, two measurements and two ways to divide a quantum system. Resources, benchmarks and reading routes. | [chapter 1](chapter1/chapter1) |
| 2 | Qubits, measurements, density matrices, Schmidt decomposition, circuits, protocols and the two-level Hamiltonian. | [chapter 2](chapter2/chapter2) |
| 3 | The four models, configuration interaction, Hartree–Fock theory, coupled cluster, fermionic mappings, DMRG, matrix product states and operators. | [chapter 3](chapter3/chapter3) |
| 4 | Hamiltonian simulation, product formulas, time series, adiabatic and imaginary-time evolution, the Magnus expansion and TEBD. | [chapter 4](chapter4/chapter4) |
| 5 | Fourier transforms, phase estimation, trial states from DMRG, conditional fidelity and the HHL algorithm. | [chapter 5](chapter5/chapter5) |
| 6 | VQE from product and DMRG states, measurement, gradients, ADAPT-VQE and QAOA. | [chapter 6](chapter6/chapter6) |
| 7 | Resolution refinement, nucleation, six energy estimators and the cost of preparing a state with a rodeo filter. | [chapter 7](chapter7/chapter7) |
| 8 | Introduction to quantum machine learning: what QML is, why quantum, the challenges, variational circuits reconsidered, the relation to Part I, data encodings | [chapter 8](chapter8/chapter8) |
| 9 | Quantum support vector machines: SVM theory, kernels, quantum feature maps and kernels, kernel estimation, QSVM, kernel-target alignment | [chapter 9](chapter9/chapter9) |
| 10 | The quantum approximate optimization algorithm: QUBO and Ising, the circuit, gradients, a double-quantum-dot register, portfolio selection, clustering | [chapter 10](chapter10/chapter10) |
| 11 | Quantum neural networks: the model and its Fourier series, shift rules, quantum Fisher information and the natural gradient, barren plateaus, regression and classification, physics-informed QNNs for differential equations | [chapter 11](chapter11/chapter11) |
| 12 | Classical and quantum autoencoders: principal component analysis and nonlinear networks, the trash-qubit cost and its lower bound, training with exact gradients and with finite shots, ground states of the Lipkin model, the relation to DMRG and matrix product states, a latent Hamiltonian | [chapter 12](chapter12/chapter12) |
| 13 | Quantum Boltzmann machines: energy-based models and the RBM, contrastive divergence, the QBM and its gradient, classical versus quantum data, Hamiltonian learning, the free-energy principle and the variational quantum thermalizer | [chapter 13](chapter13/chapter13) |
| 14 | Qubit control with feedback, exact planning, Q-learning and a measured policy with a classical equivalent | [chapter 14](chapter14/chapter14) |
| 15 | Summary and perspectives. Preparation bias, training on DMRG states, generalization of the Lipkin encoder, hardware and final projects. | [chapter 15](chapter15/chapter15) |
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
