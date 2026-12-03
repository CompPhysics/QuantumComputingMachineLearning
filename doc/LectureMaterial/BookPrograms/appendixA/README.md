# Appendix A programs: the examples of the notes in Qiskit, in the QDK and in PennyLane

The same small calculations three times: with the notes' own simulator (`own_*`, NumPy only), with IBM's Qiskit (`qiskit_*`) and with Microsoft's Quantum Development Kit (`qdk_*`, Q# sources in the `.qs` files). All three take their Hamiltonians and reference numbers from `tutorial_models.py`, so the implementations are compared on identical input. Every program runs from any working directory; a program whose framework is not installed says so and stops.

The last five programs do the same for Part II: the quantum neural network of chapter 11 (two-moons classifier, regression of a noisy cubic) with the notes' own code, Qiskit (and `qiskit-machine-learning`), Q# and PennyLane. `qnn_tutorial.py` defines the interface `FrameworkQNN` (a framework supplies `expectation(angles, thetas)`; outputs, parameter-shift gradients and the training classes of chapter 11 follow), so the data, the loss, the starting point and the optimizer are the same code in all four.

    pip install -r requirements.txt        # or only the framework you want

Tested with Python 3.13, qiskit 2.6.2, qiskit-aer 0.18.4, qiskit-ibm-runtime 0.52.1, qiskit-machine-learning 0.9.1, qdk 1.34.0, qdk-chemistry 2.4.0 and pennylane 0.45.1 (December 2026).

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
| `qdk_pairing_tools.py` | The Q# pipeline of chapter 7 (pair ansatz, refinement, rodeo) checked against the chapter-7 programs; QIR gate counts, resource estimates, noise, QDK/Chemistry; Fig. A.3 | qdk, pandas (qdk-chemistry optional) | 2 min |
| `hardware_ibm.py` | Bell state and pairing energy through Qiskit Runtime: dry run on a device noise model, `--device` for a real IBM quantum computer | qiskit-ibm-runtime, qiskit-aer | 5 s |
| `hardware_azure.py` | Q# programs compiled to QIR: dry run on the local simulator, `--submit` for an Azure Quantum target | qdk[azure] | 3 s |
| `qnn_tutorial.py` | The QNN of chapter 11 as the common problem: `FrameworkQNN`, `OwnQNN`, the data sets, `train_classifier`, `train_regressor`; reference numbers of the own code | numpy | 3 s |
| `qiskit_qnn.py` | The circuit with parameter vectors, estimator and sampler; training; `EstimatorQNN` + `NeuralNetworkClassifier` with COBYLA; shots and the noise model of a five-qubit device | qiskit, qiskit-aer, qiskit-machine-learning, qiskit-ibm-runtime | 1 min |
| `qdk_qnn.py` + `qnn_circuit.qs` | The Q# operation `QnnCircuit`; training from state dumps (one Q# call per step); QIR gate counts; shots and depolarizing noise | qdk | 40 s |
| `pennylane_qnn.py` | The circuit as a QNode; training with the classes of chapter 11 and as a PennyLane program (autodiff of the whole loss, `qml.AdamOptimizer`); the regression; training with 100 shots | pennylane | 1 min |
| `qnn_compared.py` | The four implementations side by side: Tables A.11 and A.12, Fig. A.4 | whatever is installed | 3 min |

## Conventions that differ between the tools

- **Qubit order.** The notes and the QDK put qubit 0 on the left of a basis-state label (most significant bit). Qiskit puts it on the right. `qiskit_basics.to_qiskit` builds operators from qubit indices (`SparsePauliOp.from_sparse_list`), and `Operator.reverse_qargs()` / `Statevector.reverse_qargs()` convert matrices and states. The Pauli strings of QDK/Chemistry also have qubit 0 on the right, and its spin orbitals are ordered all-up-then-all-down (`to_interleaved` converts).
- **Rotations.** `Rx, Ry, Rz(θ) = exp(−iθP/2)` in all three. Q#'s `Exp(paulis, c, qubits)` is `exp(+i c P)`; Qiskit's `PauliEvolutionGate(op, time=t)` is `exp(−i t op)`.
- **Telemetry.** The `qdk` package sends usage telemetry unless `QSHARP_PYTHON_TELEMETRY=none` is set before the import; the programs here set it.

## Notes

- `pairing_model.qs` is the Q# source written for the workshop *QDK: Tools & Applications* (QuNorth and Microsoft, December 2026), unchanged apart from its header and a last section `[book]` with the operations the appendix adds. Its reference there was the package `pairinglib`; here it is checked against the programs of chapter 7.
- In an optimization loop call compiled Q# operations (`qsharp.run(qdk.code.Name, ...)`), not `qsharp.eval` with source text: every `eval` compiles a new fragment and the calls get slower as they accumulate.
- Transpile a parametrized Qiskit circuit once, before the loop (`qiskit_pairing.compiled`): the simulator then applies elementary gates instead of exponentiating the generators at every evaluation (a factor of ten in time here).
- Qiskit and the QDK in one process (`frameworks_compared.py`, the notebook): the objects of the Q# interpreter must be released on the thread that created them, and Qiskit's primitives run jobs in worker threads. A garbage collection that starts in such a thread prints "... is unsendable, but is being dropped on another thread". The program switches the automatic collector off (`gc.disable()`) and collects in the main thread.
- For energies from shots in Qiskit use `BackendEstimatorV2(backend=AerSimulator())`, which samples `ceil(1/precision²)` shots per group of strings; the `EstimatorV2` of `qiskit-aer` adds Gaussian noise of the requested precision to the exact value instead.
- The `--device` and `--submit` paths of the two hardware programs need accounts and were not run when the programs were written; the dry runs exercise the same code up to the choice of backend.
- Numbers with shots or noise are seeded and reproducible on one installation; they can change with the versions of the simulators.
- Three things learned with the QNN programs. (i) `StatevectorSampler(seed=<int>)` restarts the same random sequence for every circuit of a batch, so all data points get the same sampling error; pass `np.random.default_rng(seed)`. (ii) `EstimatorQNN` uses `default_precision=1/64` and the statevector estimator then adds Gaussian noise of that size; set `default_precision=0.0` for exact values. (iii) In Q#, `M` followed by a reset compiles for the base profile to an extra qubit and an extra CNOT; `MResetZ` does not.
- `qdk_qnn.load()` compiles `qnn_circuit.qs` into the current interpreter when `QnnCircuit` is missing and is called before every evaluation, because another program of the folder may restart the interpreter with `qsharp.init()`.
- PennyLane: the Jacobian of all outputs by backpropagation costs one reverse pass per output; the gradient of the scalar loss costs one pass in total (a factor of twenty for the two moons). Its `AdamOptimizer` places epsilon differently from `common/optimize.Adam`, which shows as a 1e-6 difference of the loss histories.
