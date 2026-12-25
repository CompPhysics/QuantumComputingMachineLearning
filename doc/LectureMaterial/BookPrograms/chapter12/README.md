# Programs for chapter 12, Classical and Quantum Autoencoders

All programs are NumPy + matplotlib only and import the shared modules of
`../common/` (`optimize.py` with BFGS and `Adam`, `neuralnet.py`,
`models.py`, `bookplot.py`).  The circuits are simulated without noise with
real amplitudes; only `shots_training.py` includes the statistical error of
a finite number of runs.  Figures go to `../../BookFigures/chapter12/`
(PDF + PNG).  Every number quoted in `chapter12.tex` is printed by one of
them.

| Program | What it computes | Output | Runtime |
|---|---|---|---|
| `lipkin_family.py` | The class `LipkinFamily`: ground states of the Lipkin model at 81 couplings, compact (three qubits) and physical (eight qubits) encodings, training and test sets; ensemble density matrix, discarded weights, entropy, larger particle numbers | Tables 12-spectrum and 12-sizes, Fig. 12-spectrum | 3 s |
| `classical_autoencoder.py` | Linear autoencoder by gradient descent against PCA; the class `NonlinearAutoencoder` with one latent number | Fig. 12-classical | 4 s |
| `quantum_autoencoder.py` | The classes `RealCircuit` and `QuantumAutoencoder`: global and local trash cost, gradients by a backward sweep, encoding isometry, fidelities; checks of the equality with the linear loss, of the bound and of the fidelity inequalities; training from four starts | Table 12-training, Fig. 12-training | 40 s |
| `shots_training.py` | Training with parameter shifts from S = 100, 1000 and 10000 runs per circuit | Table 12-shots | 35 s |
| `reconstruction.py` | Unseen couplings, the latent Hamiltonian and the comparison with the span of selected ground states | Tables 12-reconstruction and 12-energies, Fig. 12-reconstruction | 10 s |
| `staircase.py` | An encoder built from a matrix product state without training; the autoencoder on a block of one state against the DMRG truncation | Tables 12-staircase and 12-block | 3 s |

Conventions: qubit 0 is the leftmost tensor factor; the latent qubits come
first and the trash qubits last; data matrices hold one state per column,
weighted by the square root of its probability, so that `A @ A.T` is the
density matrix of the ensemble.  The bond dimension is called `D` because
`chi` is the coupling of the Lipkin model.
