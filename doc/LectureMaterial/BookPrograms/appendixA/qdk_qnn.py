"""Appendix A, Sec. A.7 with the Microsoft Quantum Development Kit (qdk 1.34):
the quantum neural network of chapter 11 as the Q# operation QnnCircuit of
qnn_circuit.qs, trained from Python.

* QdkQNN evaluates a batch (parameter sets x data points) with one call of
  the Q# operation DumpQnn, which prepares every state on the simulator and
  dumps it; the expectation value of Z on the last qubit follows from the
  amplitudes.  With shots the operation MeasureQnn is run instead, once per
  shot, optionally with depolarizing noise.
* With the interface of qnn_tutorial.py the classifier of chapter 11 trains
  the Q# circuit unchanged.
* The compiler: the circuit diagram and the gate count of the QIR that a
  hardware target would receive.

About fifteen seconds.
"""
import os, sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")     # no usage telemetry from the notes' programs

import re
import numpy as np

from qnn_tutorial import (FrameworkQNN, OwnQNN, N_QUBITS, L_CLASSIFIER, SHOTS, moons,
                          train_classifier, agreement, shot_accuracy)

try:
    import qdk
    from qdk import qsharp
    HAVE_QDK = True
except ImportError:                       # the notes' programs must run without the QDK
    HAVE_QDK = False

HERE = pathlib.Path(__file__).resolve().parent
SOURCE = "qnn_circuit.qs"


def load():
    """Compile qnn_circuit.qs in the current Q# interpreter (started on first
    use) unless it is there already.  Checked before every evaluation, since
    another program of the folder may restart the interpreter with qsharp.init()."""
    if not hasattr(qdk.code, "QnnCircuit"):
        qsharp.eval((HERE / SOURCE).read_text())


class QdkQNN(FrameworkQNN):
    name = "QDK"

    def __init__(self, n_qubits=N_QUBITS, n_layers=L_CLASSIFIER, shots=None, seed=0, noise=None):
        super().__init__(n_qubits, n_layers, shots, seed)
        self.noise = noise                               # e.g. qsharp.DepolarizingNoise(0.01)
        self.n_runs = 0
        load()

    def expectation(self, angles, thetas):
        load()
        if self.shots is None:                           # one call, len(thetas) * len(angles) dumps
            shot = qsharp.run(qdk.code.DumpQnn, 1, angles.tolist(), thetas.tolist(), self.n,
                              save_events=True)[0]
            psi = np.array([dump.as_dense_state() for dump in shot["dumps"]])
            return (np.abs(psi) ** 2 @ self.reference.z).reshape(len(thetas), len(angles))
        f = np.empty((len(thetas), len(angles)))
        kwargs = {} if self.noise is None else {"noise": self.noise}
        for s, theta in enumerate(thetas):
            for i, phi in enumerate(angles):
                self.n_runs += 1
                results = qsharp.run(qdk.code.MeasureQnn, self.shots, phi.tolist(), theta.tolist(), self.n,
                                     seed=self.seed + 7919 * self.n_runs, **kwargs)
                ones = sum(r == qsharp.Result.One for r in results)
                f[s, i] = 1.0 - 2.0 * ones / self.shots  # <Z> = P(Zero) - P(One)
        return f


def qir_gate_count():
    """Compile QnnExample (two qubits, two layers) for the base profile and
    count the intrinsic gates of the QIR."""
    ctx = qdk.Context(target_profile=qsharp.TargetProfile.Base)
    ctx.eval((HERE / SOURCE).read_text())
    qir = str(ctx.compile(ctx.code.QnnExample))
    counts = {}
    for gate, _ in re.findall(r"@__quantum__qis__(\w+?)__(body|adj)\(", qir):
        counts[gate] = counts.get(gate, 0) + 1
    return counts


if __name__ == "__main__":
    import time
    if not HAVE_QDK:
        sys.exit("The QDK is not installed: pip install qdk")
    np.set_printoptions(precision=6, suppress=True)
    A, y, At, yt, _ = moons()

    print("=== The Q# operation QnnCircuit, two layers")
    circuit = QdkQNN()
    print(qsharp.circuit(qdk.code.QnnExample))
    counts = qir_gate_count()
    print("QIR of QnnExample for the base profile, gate calls:",
          ", ".join(f"{k} {v - 1}" for k, v in sorted(counts.items())))
    df, dg = agreement(circuit)
    print(f"against chapter 11 on 70 points: max |f - f_ref| = {df:.1e}, max |grad - grad_ref| = {dg:.1e}")
    assert df < 1e-12 and dg < 1e-12

    print("\n=== Two moons with the classifier of chapter 11, states from the QDK simulator")
    t0 = time.time()
    clf = train_classifier(circuit)
    ref = train_classifier(OwnQNN())
    print(f"loss {clf.history[-1]:.6f}, accuracy {clf.score(A, y):.3f} / {clf.score(At, yt):.3f} (training / test), "
          f"{circuit.n_circuits} circuits, {time.time() - t0:.0f} s")
    print(f"largest difference to the loss history of the own code: {np.abs(clf.history - ref.history).max():.1e}")

    print("\n=== The trained classifier with shots (all 100 points): accuracy, fraction of labels changed")
    for shots in SHOTS:
        acc, changed = shot_accuracy(clf, QdkQNN, shots, seed=3)
        print(f"{shots:5d} shots, ideal simulator:          {acc:.2f}  {changed:.2f}")
    f_exact = circuit.reference.forward(At, clf.params[:-2])
    for p in (0.01, 0.05, 0.10):
        noise = qsharp.DepolarizingNoise(p)
        acc, changed = shot_accuracy(clf, QdkQNN, 1000, seed=3, noise=noise)
        f_noisy = QdkQNN(shots=1000, seed=5, noise=noise).forward(At, clf.params[:-2])
        print(f" 1000 shots, depolarizing noise p = {p:4.2f}: {acc:.2f}  {changed:.2f}   "
              f"(f_noisy = kappa f with kappa = {f_noisy @ f_exact / (f_exact @ f_exact):.2f})")
