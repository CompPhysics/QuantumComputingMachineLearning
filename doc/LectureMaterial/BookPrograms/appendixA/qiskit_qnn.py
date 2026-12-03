"""Appendix A, Sec. A.7 with Qiskit: the quantum neural network of chapter 11
(tested with qiskit 2.6, qiskit-aer 0.18 and qiskit-machine-learning 0.9).

* The circuit of Eq. (11-model) as a QuantumCircuit with two parameter
  vectors, the data angles phi and the trainable angles theta, and the
  observable Z on the last qubit as a SparsePauliOp.
* QiskitQNN evaluates a whole batch (parameter sets x data points) as one
  job of an estimator primitive, and with shots as one job of a sampler on
  the circuit with a measurement of the last qubit.  With the interface of
  qnn_tutorial.py the classifier of chapter 11 trains it unchanged.
* The same model through qiskit-machine-learning: EstimatorQNN and
  NeuralNetworkClassifier, trained with the gradient-free COBYLA.
* Shots, and the noise model of a five-qubit device.

About one and a half minutes; the parameter-shift training (175 000
circuits) takes most of it.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from qnn_tutorial import (FrameworkQNN, OwnQNN, N_QUBITS, L_CLASSIFIER, SHOTS, moons,
                          train_classifier, agreement, shot_accuracy)

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler, BackendSamplerV2
    HAVE_QISKIT = True
except ImportError:                       # the notes' programs must run without Qiskit
    HAVE_QISKIT = False


def qnn_circuit(n, L, measure=False):
    """Fig. 11-circuit.  The trainable angles are ordered as in chapter 11:
    layer, axis (y, z), qubit.  The CNOT ladder runs from qubit 0 to n-1 and
    the output is read on qubit n-1; qubit indices mean the same in Qiskit
    and in the notes, only the printed bit strings are reversed."""
    phi, theta = ParameterVector("phi", n), ParameterVector("theta", 2 * n * L)
    qc = QuantumCircuit(n, 1) if measure else QuantumCircuit(n)
    for l in range(L):
        for q in range(n):
            qc.ry(phi[q], q)                             # S(x)
        for q in range(n):
            qc.ry(theta[2 * n * l + q], q)               # W_l
            qc.rz(theta[2 * n * l + n + q], q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    if measure:
        qc.measure(n - 1, 0)
    return qc, phi, theta


class QiskitQNN(FrameworkQNN):
    """Exact values from an estimator (Aer if installed), shots from a
    sampler; `backend` = a noisy AerSimulator for a device model."""
    name = "Qiskit"

    def __init__(self, n_qubits=N_QUBITS, n_layers=L_CLASSIFIER, shots=None, seed=0, backend=None):
        super().__init__(n_qubits, n_layers, shots, seed)
        self.circuit, self.phi, self.theta = qnn_circuit(self.n, self.L)
        self.observable = SparsePauliOp.from_sparse_list([("Z", [self.n - 1], 1.0)], num_qubits=self.n)
        try:
            from qiskit_aer.primitives import EstimatorV2 as AerEstimator
            self.estimator = AerEstimator(options={"default_precision": 0.0})
        except ImportError:
            self.estimator = StatevectorEstimator()
        self.measured = qnn_circuit(self.n, self.L, measure=True)[0]
        if backend is None:
            # a Generator, not an integer: an integer seed restarts the random stream for
            # every circuit of a batch, and all data points get the same sampling error
            self.sampler = StatevectorSampler(seed=np.random.default_rng(seed))
        else:                                            # gates and layout of the device
            self.measured = transpile(self.measured, backend, optimization_level=1, seed_transpiler=seed)
            self.sampler = BackendSamplerV2(backend=backend, options={"seed_simulator": seed})

    def bindings(self, angles, thetas):
        """One row of parameter values per circuit, shape (S, N, n + P); the
        parameters of a circuit are sorted by name, phi before theta."""
        S, N = len(thetas), len(angles)
        return np.concatenate([np.broadcast_to(angles[None], (S, N, self.n)),
                               np.broadcast_to(thetas[:, None], (S, N, self.n_params))], axis=2)

    def expectation(self, angles, thetas):
        values = self.bindings(angles, thetas)
        if self.shots is None:
            job = self.estimator.run([(self.circuit, self.observable, values)])
            return job.result()[0].data.evs
        job = self.sampler.run([(self.measured, values)], shots=self.shots)
        bits = job.result()[0].data.c.array              # (S, N, shots, 1), entries 0 or 1
        return 1.0 - 2.0 * bits[..., 0].mean(axis=-1)    # <Z> = P(0) - P(1)


def machine_learning_classifier(theta0, maxiter=150):
    """The route of qiskit-machine-learning: the circuit wrapped as an
    EstimatorQNN and trained by NeuralNetworkClassifier on the square loss
    with COBYLA.  The model is f itself, without the output scale and offset."""
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.algorithms import NeuralNetworkClassifier
    from qiskit_machine_learning.optimizers import COBYLA
    qc, phi, theta = qnn_circuit(N_QUBITS, L_CLASSIFIER)
    observable = SparsePauliOp.from_sparse_list([("Z", [N_QUBITS - 1], 1.0)], num_qubits=N_QUBITS)
    network = EstimatorQNN(circuit=qc, observables=observable, input_params=list(phi),
                           weight_params=list(theta), estimator=StatevectorEstimator(),
                           default_precision=0.0)
    losses = []
    classifier = NeuralNetworkClassifier(network, optimizer=COBYLA(maxiter=maxiter), loss="squared_error",
                                         initial_point=theta0,
                                         callback=lambda weights, loss: losses.append(loss))
    A, y = moons()[:2]
    classifier.fit(A, y)
    return classifier, network, np.array(losses)


def device_model(seed=0):
    """AerSimulator with the noise model, gates and coupling map of the
    five-qubit backend FakeManilaV2 (qiskit-ibm-runtime)."""
    from qiskit_aer import AerSimulator
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    return AerSimulator.from_backend(FakeManilaV2(), seed_simulator=seed)


if __name__ == "__main__":
    import time, warnings
    if not HAVE_QISKIT:
        sys.exit("Qiskit is not installed: pip install qiskit qiskit-aer qiskit-machine-learning")
    warnings.simplefilter("ignore")
    np.set_printoptions(precision=6, suppress=True)
    A, y, At, yt, _ = moons()

    print("=== The circuit, two layers")
    print(qnn_circuit(2, 2)[0].draw(fold=110))
    circuit = QiskitQNN()
    print("parameters in the order of the circuit:", [p.name for p in circuit.circuit.parameters][:4], "...")
    df, dg = agreement(circuit)
    print(f"against chapter 11 on 70 points: max |f - f_ref| = {df:.1e}, max |grad - grad_ref| = {dg:.1e}")
    assert df < 1e-12 and dg < 1e-12

    print(f"\n=== Two moons with the classifier of chapter 11, circuits from the {type(circuit.estimator).__module__.split('.')[0]} estimator")
    t0 = time.time()
    clf = train_classifier(circuit)
    ref = train_classifier(OwnQNN())
    print(f"loss {clf.history[-1]:.6f}, accuracy {clf.score(A, y):.3f} / {clf.score(At, yt):.3f} (training / test), "
          f"{circuit.n_circuits} circuits, {time.time() - t0:.0f} s")
    print(f"largest difference to the loss history of the own code: {np.abs(clf.history - ref.history).max():.1e}")

    print("\n=== The same data with qiskit-machine-learning: EstimatorQNN + NeuralNetworkClassifier, COBYLA")
    try:
        t0 = time.time()
        ml, network, losses = machine_learning_classifier(circuit.random_parameters(0))
        f_ml = network.forward(A, ml.weights)[:, 0]
        assert np.allclose(f_ml, circuit.reference.forward(A, ml.weights))
        print(f"{len(losses)} evaluations of the loss, last value {losses[-1]:.4f}; "
              f"accuracy {ml.score(A, y):.3f} / {ml.score(At, yt):.3f}, {time.time() - t0:.0f} s")
        _, grad = network.backward(A[:5], ml.weights)
        assert np.allclose(grad[:, 0, :], circuit.reference.gradient(A[:5], ml.weights))
        print("EstimatorQNN.backward (ParamShiftEstimatorGradient) agrees with Eq. (11-shift)")
    except ImportError:
        print("qiskit-machine-learning is not installed: pip install qiskit-machine-learning")

    print("\n=== The trained classifier with shots (all 100 points): accuracy, fraction of labels changed")
    for shots in SHOTS:
        acc, changed = shot_accuracy(clf, QiskitQNN, shots, seed=3)
        print(f"{shots:5d} shots, ideal sampler:      {acc:.2f}  {changed:.2f}")
    try:
        backend = device_model(seed=3)
        noisy = QiskitQNN(shots=1000, seed=3, backend=backend)
        ops = noisy.measured.count_ops()
        acc, changed = shot_accuracy(clf, QiskitQNN, 1000, seed=3, backend=backend)
        f_noisy = noisy.forward(At, clf.params[:-2])
        f_exact = circuit.reference.forward(At, clf.params[:-2])
        print(f" 1000 shots, noise of fake_manila: {acc:.2f}  {changed:.2f}   "
              f"({ops.get('cx', 0)} CNOT, {ops.get('sx', 0) + ops.get('x', 0)} sx/x after transpilation; "
              f"f_noisy = kappa f with kappa = {f_noisy @ f_exact / (f_exact @ f_exact):.2f})")
    except ImportError:
        print("device noise model skipped: pip install qiskit-aer qiskit-ibm-runtime")
