"""Appendix A, Sec. A.7: the quantum neural network of chapter 11 as the
common problem of the framework programs.

The model is Eq. (11-model): n qubits, L layers, each layer the angle
encoding prod_q R_y(phi_q), the trainable rotations R_z(theta^z_lq) R_y(theta^y_lq)
and a CNOT ladder; the output is f = <Z_{n-1}>.  The programs qiskit_qnn.py,
qdk_qnn.py and pennylane_qnn.py build this circuit with their framework and
hand it to the training classes of chapter 11 through the interface below,
so the loss, the optimizer and the data are the same lines of code in all
four cases and only the evaluation of the circuit changes.

    FrameworkQNN(n_qubits, n_layers, shots=None, seed=0)
        .expectation(angles (N, n), thetas (S, P))   supplied by the framework: (S, N) values of f
        .forward(angles, theta), .gradient(angles, theta)   as chapter11/qnn.py; the
                                  gradient is the parameter-shift rule, Eq. (11-shift)
        .n_circuits               circuits evaluated so far
    OwnQNN                        the NumPy circuit of chapter 11 behind this interface
    moons(), cubic()              the two data sets of Sec. 11.7 as encoding angles
    train_classifier(circuit), train_regressor(circuit)   QNNClassifier / QNNRegressor
                                  of chapter 11 with `circuit` in place of their own
    agreement(circuit)            largest deviation of f and its gradient from chapter 11

With shots=S every expectation value is the mean of S measurements of Z on
the last qubit.  Run as a script the program prints the reference numbers
(NumPy only, three seconds).
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from qnn import QNN
from training import QNNClassifier, QNNRegressor
from datasets import two_moons, train_test_split, Scaler
from regression import data as cubic_data

N_QUBITS = 2
L_CLASSIFIER, L_REGRESSOR = 3, 4          # layers: Table 11-classifier and Table 11-regression
STEPS_CLASSIFIER, STEPS_REGRESSOR = 100, 400
SHOTS = (10, 100, 1000)


class FrameworkQNN:
    """The interface of chapter 11's QNN for a circuit evaluated elsewhere."""
    name = "framework"

    def __init__(self, n_qubits=N_QUBITS, n_layers=L_CLASSIFIER, shots=None, seed=0):
        self.reference = QNN(n_qubits, n_layers)
        self.n, self.L, self.n_params = n_qubits, n_layers, self.reference.n_params
        self.shots, self.seed = shots, seed
        self.n_circuits = 0

    def random_parameters(self, rng=0):
        return self.reference.random_parameters(rng)

    def expectation(self, angles, thetas):
        raise NotImplementedError

    def forward(self, angles, theta):
        theta = np.asarray(theta, float)
        A = np.atleast_2d(np.asarray(angles, float))
        f = np.asarray(self.expectation(A, np.atleast_2d(theta)), float)
        self.n_circuits += f.size
        return f[0] if theta.ndim == 1 else f

    def gradient(self, angles, theta):
        """Eq. (11-shift): 2P shifted parameter sets, one batch of circuits."""
        P = self.n_params
        T = np.repeat(np.asarray(theta, float)[None, :], 2 * P, axis=0)
        T[np.arange(P), np.arange(P)] += np.pi / 2
        T[P + np.arange(P), np.arange(P)] -= np.pi / 2
        f = self.forward(angles, T)                      # (2P, N)
        return 0.5 * (f[:P] - f[P:]).T


class OwnQNN(FrameworkQNN):
    """Chapter 11's simulator; shots are drawn from the exact probabilities."""
    name = "own code"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rng = np.random.default_rng(self.seed)

    def expectation(self, angles, thetas):
        f = self.reference.forward(angles, thetas)
        if self.shots is None:
            return f
        ones = self.rng.binomial(self.shots, np.clip((1 - f) / 2, 0, 1))    # outcomes -1
        return 1 - 2 * ones / self.shots


# ---------------------------------------------------------------- the data
def moons():
    """Two moons of Sec. 11.7.2: 100 points, 70/30 split, features rescaled
    into [0, pi] with the range of the training set.  Returns the angles and
    labels of the training and of the test set, and the points themselves."""
    X, y = two_moons(100, 0.15)
    Xtr, Xte, ytr, yte = train_test_split(X, y, 0.3, rng=0)
    sc = Scaler("angle").fit(Xtr)
    return sc.transform(Xtr), ytr, sc.transform(Xte), yte, (sc, Xtr, Xte)


def cubic():
    """The noisy cubic of Sec. 11.7.1: x in [-2, 2] -> angle pi x / 4 on every
    qubit, targets standardised with the training set.  Returns the encoding
    function, the training angles and targets, and the raw data."""
    x_tr, y_tr, x_te, y_te = cubic_data()
    mean, scale = y_tr.mean(), y_tr.std()
    enc = lambda x: np.pi * (np.atleast_1d(x) / 4.0)[:, None] * np.ones((1, N_QUBITS))
    return enc, enc(x_tr), (y_tr - mean) / scale, (x_tr, y_tr, x_te, y_te, mean, scale)


# ---------------------------------------------------------------- training
def train_classifier(circuit, steps=STEPS_CLASSIFIER, lr=0.1, rng=0):
    A, y = moons()[:2]
    model = QNNClassifier(circuit.n, circuit.L)
    model.qnn = circuit                                  # the only change to chapter 11
    return model.fit(A, y, steps=steps, lr=lr, rng=rng)


def train_regressor(circuit, steps=STEPS_REGRESSOR, lr=0.05, rng=1):
    _, A, t, _ = cubic()
    model = QNNRegressor(circuit.n, circuit.L)
    model.qnn = circuit
    return model.fit(A, t, steps=steps, lr=lr, rng=rng)


def regression_errors(model):
    """Mean squared errors on the training and the test set, original units."""
    enc, _, _, (x_tr, y_tr, x_te, y_te, mean, scale) = cubic()
    pred = lambda x: scale * model.predict(enc(x)) + mean
    return np.mean((pred(x_tr) - y_tr) ** 2), np.mean((pred(x_te) - y_te) ** 2)


def agreement(circuit, rng=0):
    """max |f - f_ref| and max |grad f - grad f_ref| on the two-moons training
    angles for random parameters."""
    A = moons()[0]
    theta = circuit.random_parameters(rng)
    ref = circuit.reference
    return (np.abs(circuit.forward(A, theta) - ref.forward(A, theta)).max(),
            np.abs(circuit.gradient(A, theta) - ref.gradient(A, theta)).max())


def shot_accuracy(model, circuit_class, shots, **kwargs):
    """A trained classifier with its circuit measured `shots` times per data
    point by `circuit_class`: accuracy on the 100 points of the data set and
    fraction of them whose label differs from the exact prediction."""
    A, y, At, yt, _ = moons()
    A, y = np.vstack([A, At]), np.concatenate([y, yt])
    exact = model.predict(A)
    sampled = QNNClassifier(model.qnn.n, model.qnn.L)
    sampled.qnn = circuit_class(model.qnn.n, model.qnn.L, shots=shots, **kwargs)
    sampled.params = model.params
    labels = sampled.predict(A)
    return float(np.mean(labels == y)), float(np.mean(labels != exact))


if __name__ == "__main__":
    import time
    np.set_printoptions(precision=6, suppress=True)
    A, y, At, yt, _ = moons()

    print("=== The model: n = 2 qubits, L layers, P = 2 n L angles, output <Z_1>")
    own = OwnQNN(N_QUBITS, L_CLASSIFIER)
    theta = own.random_parameters(0)
    print(f"L = {own.L}: {own.n_params} parameters; f at the first three training points",
          own.forward(A[:3], theta))
    one = QNN(N_QUBITS, 1)
    t1 = one.random_parameters(0)
    product = np.prod(np.cos(A[:3] + t1[:N_QUBITS]), axis=1)
    assert np.allclose(one.forward(A[:3], t1), product)
    print("L = 1: f = cos(phi_0 + theta^y_0) cos(phi_1 + theta^y_1), Eq. (11-productform): checked")

    print(f"\n=== Two moons, L = {L_CLASSIFIER}, {STEPS_CLASSIFIER} Adam steps with parameter-shift gradients")
    t0 = time.time()
    clf = train_classifier(own)
    print(f"loss {clf.history[0]:.4f} -> {clf.history[-1]:.6f}; accuracy {clf.score(A, y):.3f} (training), "
          f"{clf.score(At, yt):.3f} (test); {own.n_circuits} circuits, {time.time() - t0:.1f} s")
    exact = np.mean(clf.predict(np.vstack([A, At])) == np.concatenate([y, yt]))
    print(f"all 100 points: accuracy {exact:.2f} exactly; with shots (accuracy, labels changed): " + ", ".join(
        "{}: {:.2f}, {:.2f}".format(s, *shot_accuracy(clf, OwnQNN, s, seed=3)) for s in SHOTS))

    print(f"\n=== The noisy cubic, L = {L_REGRESSOR}, {STEPS_REGRESSOR} Adam steps")
    t0 = time.time()
    reg = train_regressor(OwnQNN(N_QUBITS, L_REGRESSOR))
    mse_tr, mse_te = regression_errors(reg)
    print(f"loss {reg.history[-1]:.6f} (standardised); mean squared error {mse_tr:.4f} (training), "
          f"{mse_te:.4f} (test); noise floor {0.15 ** 2:.4f}; {time.time() - t0:.1f} s")
