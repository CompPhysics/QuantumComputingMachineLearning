# Appendix A programs: the examples of the notes in Qiskit, in the QDK and in PennyLane

The same small calculations three times: with the notes' own simulator (`own_*`, NumPy only), with IBM's Qiskit (`qiskit_*`) and with Microsoft's Quantum Development Kit (`qdk_*`, Q# sources in the `.qs` files). All three take their Hamiltonians and reference numbers from `tutorial_models.py`, so the implementations are compared on identical input. Every program runs from any working directory; a program whose framework is not installed says so and stops.

The last five programs do the same for Part II: the quantum neural network of chapter 11 (two-moons classifier, regression of a noisy cubic) with the notes' own code, Qiskit (and `qiskit-machine-learning`), Q# and PennyLane. `qnn_tutorial.py` defines the interface `FrameworkQNN` (a framework supplies `expectation(angles, thetas)`; outputs, parameter-shift gradients and the training classes of chapter 11 follow), so the data, the loss, the starting point and the optimizer are the same code in all four.

    pip install -r requirements.txt        # or only the framework you want

Tested with Python 3.13, qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, qiskit-machine-learning 0.9.1, qdk 1.34.0 (with the extras `ec` and `azure`: qodec 0.2.2, paulimer 0.2.11), qdk-chemistry 2.4.0 and pennylane 0.45.1 (December 2026).

| Program | Purpose | Needs | Runtime |
|---|---|---|---:|
| `tutorial_models.py` | The 2×2 and 4×4 Hamiltonians and the pairing model in both encodings as Pauli sums; exact spectra | numpy | 1 s |
| `own_basics.py` | Gates, Bell state, VQE for the 2×2 and 4×4 Hamiltonians against λ; Fig. A.1 | numpy | 2 s |
| `qiskit_basics.py` | The same with `QuantumCircuit`, `SparsePauliOp` and the primitives | qiskit, qiskit-aer, scipy | 9 s |
| `qdk_basics.py` + `basics.qs` | The same with Q# operations driven from Python | qdk | 3 s |
| `own_pairing.py` | VQE for the pairing model (2 and 4 levels, compact and orbital encoding, UCCD and six pair transfers), scan in g | numpy | 2 s |
| `qiskit_pairing.py` | The same; transpiled CNOT counts; shots and device noise models | qiskit, qiskit-aer, qiskit-ibm-runtime, scipy | 40 s |
| `qdk_pairing.py` + `pairing_compact.qs`, `pairing_model.qs` | The same; gate counts from QIR; shots and depolarizing noise | qdk | 40 s |
| `frameworks_compared.py` | All three side by side: energies, evaluations, gate counts, noisy energies; Fig. A.2 | whatever is installed | 1 min |
| `qdk_pairing_setup.py` | Shared by the four programs below: constants, `start()` and `context(profile)` (Q# source loaded for the unrestricted, base or adaptive profile), `Reference` (exact numbers of chapter 7), `uccd_angles()`, `complete_programs()` (ansatz or refinement followed by two rodeo cycles), `as_bits`, `seniority_zero` | qdk | 2 s |
| `qdk_pairing_tools.py` | The Q# pipeline of chapter 7 (pair ansatz, refinement, rodeo) checked against the chapter-7 programs; occupation numbers from shots and the refinement against the adiabatic time; QIR gate counts; native gates and a sampled run on the neutral-atom device model; resource estimates; noise; QDK/Chemistry (integrals, solver, mapper, state preparation, energy from shots, iterative phase estimation); Fig. A.3 | qdk, pandas (qdk-chemistry optional) | 4 min |
| `qdk_pairing_isa.py` | The resource estimates by instruction sets (`qdk.qre`): traces gate by gate (a third count next to the rule of chapter 7 and the QIR), required and provided instruction sets, Pareto fronts with a slowed logical clock and the composition of every point, three sources of T states, two measures of effort, the coarse term in both measures; Fig. A.5 | qdk, pandas | 15 s |
| `qdk_pairing_ec.py` + `pairing_logical_c4.qs` | Error detection with the [[4,2,2]] code C4, one block per level: code profile, baseline qodec of `qdk.ec`, the protocol with distance-two gadgets and the pair operator `x_all` (saved to `azure_submission/c4_pairing_qodec/qodec.yaml`), the encoded Hartree-Fock determinant without and with circuit noise in five readings; Fig. A.6 | qdk[ec] | 2.5 min |
| `hardware_ibm.py` | Bell state and pairing energy through Qiskit Runtime: dry run on a device noise model, `--device` for a real IBM quantum computer | qiskit-ibm-runtime, qiskit-aer | 5 s |
| `hardware_azure.py` | Q# programs compiled to QIR: dry run on the local simulator, `--submit` for an Azure Quantum target. The dry run also compiles, validates and stores three pairing programs in `azure_submission/` (pair ansatz, determinant with one rodeo cycle, encoded determinant); `--job <name>` submits one of them | qdk[azure] (qdk[ec] for the encoded program) | 1 min |
| `qnn_tutorial.py` | The QNN of chapter 11 as the common problem: `FrameworkQNN`, `OwnQNN`, the data sets, `train_classifier`, `train_regressor`; reference numbers of the own code | numpy | 3 s |
| `qiskit_qnn.py` | The circuit with parameter vectors, estimator and sampler; training; `EstimatorQNN` + `NeuralNetworkClassifier` with COBYLA; shots and the noise model of a five-qubit device | qiskit, qiskit-aer, qiskit-machine-learning, qiskit-ibm-runtime | 1 min |
| `qdk_qnn.py` + `qnn_circuit.qs` | The Q# operation `QnnCircuit`; training from state dumps (one Q# call per step); QIR gate counts; shots and depolarizing noise | qdk | 40 s |
| `pennylane_qnn.py` | The circuit as a QNode; training with the classes of chapter 11 and as a PennyLane program (autodiff of the whole loss, `qml.AdamOptimizer`); the regression; training with 100 shots | pennylane | 1 min |
| `qnn_compared.py` | The four implementations side by side: Tables A.19 and A.20, Fig. A.7 | whatever is installed | 3 min |

## Conventions that differ between the tools

- **Qubit order.** The notes and the QDK put qubit 0 on the left of a basis-state label (most significant bit). Qiskit puts it on the right. `qiskit_basics.to_qiskit` builds operators from qubit indices (`SparsePauliOp.from_sparse_list`), and `Operator.reverse_qargs()` / `Statevector.reverse_qargs()` convert matrices and states. The Pauli strings of QDK/Chemistry also have qubit 0 on the right, and its spin orbitals are ordered all-up-then-all-down (`to_interleaved` converts).
- **Rotations.** `Rx, Ry, Rz(θ) = exp(−iθP/2)` in all three. Q#'s `Exp(paulis, c, qubits)` is `exp(+i c P)`; Qiskit's `PauliEvolutionGate(op, time=t)` is `exp(−i t op)`.
- **Telemetry.** The `qdk` package sends usage telemetry unless `QSHARP_PYTHON_TELEMETRY=none` is set before the import; the programs here set it.

## Notes

- `pairing_model.qs` is the Q# source written for the workshop *QDK: Tools & Applications* (QuNorth and Microsoft, December 2026), unchanged apart from its header and a last section `[book]` with the operations the appendix adds. Its reference there was the package `pairinglib`; here it is checked against the programs of chapter 7. `pairing_logical_c4.qs` is the logical program of the same material, unchanged apart from its header.
- The programs `qdk_pairing_isa.py`, `qdk_pairing_ec.py` and the pairing part of `hardware_azure.py` are ports of sections 6, 8 and 9 of the workshop notebook `PairingQDK.ipynb` (`BookMaterial/` of the quantum-computing book, `doc/Book`), with the chapter-7 programs in place of `pairinglib`. They reproduce its printed numbers, and the files written to `azure_submission/` are identical to those of the workshop folder except for the last digits of the ansatz angles.
- `azure_submission/` holds generated files (three QIR programs and the qodec); the two programs that write them validate them first. Nothing has been submitted to Azure Quantum.
- QDK/Chemistry: with the two-electron tensor reduced to (pq|pq), version 2.3 gave different operators in the solver and in the qubit mapper; in 2.4 they agree. The energy estimator is seeded by default and returns 0.686 ± 0.033 (2.4) or 0.636 ± 0.029 (2.3) for the same 50 000 shots.
- `qdk.qre`: enumerating a query on an architecture object changes the count of instruction sets that a later `estimate` with the same object reports (1296 instead of 1248); `qdk_pairing_isa.py` enumerates on a separate object. The number of estimates within the error budget on the neutral-atom model varied between runs (788 or 790).
- In an optimization loop call compiled Q# operations (`qsharp.run(qdk.code.Name, ...)`), not `qsharp.eval` with source text: every `eval` compiles a new fragment and the calls get slower as they accumulate.
- Transpile a parametrized Qiskit circuit once, before the loop (`qiskit_pairing.compiled`): the simulator then applies elementary gates instead of exponentiating the generators at every evaluation (a factor of ten in time here).
- Qiskit and the QDK in one process (`frameworks_compared.py`, the notebook): the objects of the Q# interpreter must be released on the thread that created them, and Qiskit's primitives run jobs in worker threads. A garbage collection that starts in such a thread prints "... is unsendable, but is being dropped on another thread". The program switches the automatic collector off (`gc.disable()`) and collects in the main thread.
- For energies from shots in Qiskit use `BackendEstimatorV2(backend=AerSimulator())`, which samples `ceil(1/precision²)` shots per group of strings; the `EstimatorV2` of `qiskit-aer` adds Gaussian noise of the requested precision to the exact value instead.
- The `--device` and `--submit` paths of the two hardware programs need accounts and were not run when the programs were written; the dry runs exercise the same code up to the choice of backend.
- Numbers with shots or noise are seeded and reproducible on one installation; they can change with the versions of the simulators.
- Three things learned with the QNN programs. (i) `StatevectorSampler(seed=<int>)` restarts the same random sequence for every circuit of a batch, so all data points get the same sampling error; pass `np.random.default_rng(seed)`. (ii) `EstimatorQNN` uses `default_precision=1/64` and the statevector estimator then adds Gaussian noise of that size; set `default_precision=0.0` for exact values. (iii) In Q#, `M` followed by a reset compiles for the base profile to an extra qubit and an extra CNOT; `MResetZ` does not.
- `qdk_qnn.load()` compiles `qnn_circuit.qs` into the current interpreter when `QnnCircuit` is missing and is called before every evaluation, because another program of the folder may restart the interpreter with `qsharp.init()`.
- PennyLane: the Jacobian of all outputs by backpropagation costs one reverse pass per output; the gradient of the scalar loss costs one pass in total (a factor of twenty for the two moons). Its `AdamOptimizer` places epsilon differently from `common/optimize.Adam`, which shows as a 1e-6 difference of the loss histories.
