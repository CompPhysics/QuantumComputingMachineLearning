"""Appendix A, Sec. A.7 with PennyLane (tested with pennylane 0.45): the
quantum neural network of chapter 11 as a QNode, with gradients from
automatic differentiation.

* The circuit of Eq. (11-model) as a quantum function; parameter
  broadcasting evaluates all data points in one call.
* PennyLaneQNN puts it behind the interface of qnn_tutorial.py, and the
  classifier of chapter 11 trains it unchanged; the Jacobian comes from
  backpropagation through the simulator (shots=None) or from the
  parameter-shift rule on sampled values (shots=S).
* The route of PennyLane itself: the whole loss, circuit and classical
  output layer together, differentiated automatically and minimized with
  qml.AdamOptimizer -- for the two moons and for the noisy cubic of
  Sec. 11.7.1.
* Training with 100 shots per circuit.

About forty seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from qnn_tutorial import (FrameworkQNN, OwnQNN, N_QUBITS, L_CLASSIFIER, L_REGRESSOR, SHOTS,
                          STEPS_CLASSIFIER, STEPS_REGRESSOR, moons, cubic, train_classifier,
                          train_regressor, regression_errors, agreement, shot_accuracy)

try:
    import pennylane as qml
    from pennylane import numpy as pnp     # NumPy with automatic differentiation
    HAVE_PENNYLANE = True
except ImportError:                       # the notes' programs must run without PennyLane
    HAVE_PENNYLANE = False


def qnn_qnode(n, L, diff_method="backprop", shots=None, seed=None):
    """f(x; theta) of Eq. (11-model) as a QNode.  `angles` has shape (n,) or
    (N, n): a leading axis is a batch (parameter broadcasting)."""
    dev = qml.device("default.qubit", wires=n, seed=seed)

    @qml.qnode(dev, diff_method=diff_method)
    def qnode(angles, theta):
        for l in range(L):
            for q in range(n):
                qml.RY(angles[..., q], wires=q)               # S(x)
            for q in range(n):
                qml.RY(theta[2 * n * l + q], wires=q)         # W_l
                qml.RZ(theta[2 * n * l + n + q], wires=q)
            for q in range(n - 1):
                qml.CNOT(wires=[q, q + 1])
        return qml.expval(qml.PauliZ(n - 1))

    return qnode if shots is None else qml.set_shots(qnode, shots=shots)


class PennyLaneQNN(FrameworkQNN):
    name = "PennyLane"

    def __init__(self, n_qubits=N_QUBITS, n_layers=L_CLASSIFIER, shots=None, seed=0):
        super().__init__(n_qubits, n_layers, shots, seed)
        method = "backprop" if shots is None else "parameter-shift"
        self.qnode = qnn_qnode(self.n, self.L, method, shots, seed)

    def expectation(self, angles, thetas):
        return np.array([self.qnode(angles, theta) for theta in thetas])

    def gradient(self, angles, theta):
        """The Jacobian d f(x_i) / d theta_mu, shape (N, P), by automatic
        differentiation; with shots PennyLane applies the shift rule itself."""
        self.n_circuits += len(angles) * (1 if self.shots is None else 2 * self.n_params)
        jacobian = qml.jacobian(self.qnode, argnums=1)
        return np.array(jacobian(pnp.array(angles, requires_grad=False),
                                 pnp.array(theta, requires_grad=True)))


def train_native(angles, targets, n_layers, steps, lr, rng):
    """Training as a PennyLane program: the loss mean (a f + b - y)^2 is one
    differentiable function of all parameters (theta, a, b); qml.AdamOptimizer
    gets its gradient by backpropagation, one reverse pass per step."""
    qnode = qnn_qnode(N_QUBITS, n_layers)
    A = pnp.array(angles, requires_grad=False)
    y = pnp.array(targets, requires_grad=False)

    def loss(params):
        f = qnode(A, params[:-2])
        return pnp.mean((params[-2] * f + params[-1] - y) ** 2)

    theta0 = OwnQNN(N_QUBITS, n_layers).random_parameters(rng)      # the start of chapter 11
    params = pnp.array(np.concatenate([theta0, [1.0, 0.0]]), requires_grad=True)
    optimizer = qml.AdamOptimizer(stepsize=lr, beta1=0.9, beta2=0.999, eps=1e-8)
    history = []
    for _ in range(steps):
        params, value = optimizer.step_and_cost(loss, params)
        history.append(float(value))
    return np.array(params), np.array(history)


if __name__ == "__main__":
    import time, warnings
    if not HAVE_PENNYLANE:
        sys.exit("PennyLane is not installed: pip install pennylane")
    warnings.simplefilter("ignore")
    np.set_printoptions(precision=6, suppress=True)
    A, y, At, yt, _ = moons()

    print("=== The QNode, two layers")
    theta2 = OwnQNN(2, 2).random_parameters(0)
    print(qml.draw(qnn_qnode(2, 2), decimals=2, max_length=110)(A[0], theta2))
    circuit = PennyLaneQNN()
    df, dg = agreement(circuit)
    print(f"against chapter 11 on 70 points: max |f - f_ref| = {df:.1e}, max |grad - grad_ref| = {dg:.1e}  (backpropagation)")
    assert df < 1e-12 and dg < 1e-12
    shift = qnn_qnode(N_QUBITS, L_CLASSIFIER, "parameter-shift")
    theta = pnp.array(circuit.random_parameters(0), requires_grad=True)
    J_shift = np.array(qml.jacobian(shift, argnums=1)(pnp.array(A, requires_grad=False), theta))
    print(f"diff_method='parameter-shift' against backpropagation: {np.abs(J_shift - circuit.gradient(A, np.array(theta))).max():.1e}")

    print("\n=== Two moons with the classifier of chapter 11, Jacobians from PennyLane")
    t0 = time.time()
    clf = train_classifier(circuit)
    ref = train_classifier(OwnQNN())
    print(f"loss {clf.history[-1]:.6f}, accuracy {clf.score(A, y):.3f} / {clf.score(At, yt):.3f} (training / test), {time.time() - t0:.0f} s")
    print(f"largest difference to the loss history of the own code: {np.abs(clf.history - ref.history).max():.1e}")

    print("\n=== The same as a PennyLane program: automatic differentiation of the whole loss, qml.AdamOptimizer")
    t0 = time.time()
    params, history = train_native(A, y, L_CLASSIFIER, STEPS_CLASSIFIER, 0.1, 0)
    native = train_classifier(OwnQNN(), steps=0); native.params = params
    print(f"loss {history[-1]:.6f}, accuracy {native.score(A, y):.3f} / {native.score(At, yt):.3f}, {time.time() - t0:.1f} s; "
          f"largest difference to the loss history of the own code: {np.abs(history - ref.history).max():.1e}")

    print(f"\n=== The noisy cubic of Sec. 11.7.1, L = {L_REGRESSOR}, {STEPS_REGRESSOR} steps, the same way")
    enc, A_c, t_c, _ = cubic()
    t0 = time.time()
    params, history = train_native(A_c, t_c, L_REGRESSOR, STEPS_REGRESSOR, 0.05, 1)
    t_native = time.time() - t0
    reg = train_regressor(OwnQNN(N_QUBITS, L_REGRESSOR), steps=0); reg.params = params
    mse = regression_errors(reg)
    t0 = time.time()
    own = train_regressor(OwnQNN(N_QUBITS, L_REGRESSOR))
    print(f"PennyLane: loss {history[-1]:.6f}, mean squared error {mse[0]:.4f} / {mse[1]:.4f} (training / test), {t_native:.0f} s")
    print("own code:  loss {:.6f}, mean squared error {:.4f} / {:.4f}, {:.0f} s".format(
        own.history[-1], *regression_errors(own), time.time() - t0))
    print(f"largest difference of the two loss histories: {np.abs(history - own.history).max():.1e}")

    print("\n=== The trained classifier with shots (all 100 points): accuracy, fraction of labels changed")
    for shots in SHOTS:
        acc, changed = shot_accuracy(clf, PennyLaneQNN, shots, seed=3)
        print(f"{shots:5d} shots: {acc:.2f}  {changed:.2f}")

    print("\n=== Training with 100 shots per circuit (parameter-shift gradients from sampled values)")
    t0 = time.time()
    sampled = PennyLaneQNN(shots=100, seed=1)
    noisy = train_classifier(sampled)
    exact = train_classifier(OwnQNN(), steps=0); exact.params = noisy.params      # evaluate without shot noise
    print(f"sampled loss {noisy.history[0]:.3f} -> mean of the last ten steps {noisy.history[-10:].mean():.3f}; "
          f"exact accuracy of the result {exact.score(A, y):.3f} / {exact.score(At, yt):.3f}, {time.time() - t0:.0f} s")
