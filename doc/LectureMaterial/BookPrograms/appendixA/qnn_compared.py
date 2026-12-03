"""Appendix A, Sec. A.7: the quantum neural network in four implementations.

Runs the notes' own code (chapter 11), Qiskit, the QDK and PennyLane --
whichever are installed -- on the two-moons classifier of Sec. 11.7.2 and
collects

* the agreement of outputs and gradients with chapter 11, the result of the
  same 100 Adam steps and the wall time (Table A.qnn), with the two routes
  the frameworks offer themselves: qiskit-machine-learning with COBYLA and
  PennyLane with automatic differentiation of the whole loss;
* the trained classifier measured with 10, 100 and 1000 shots and with
  noise (Table A.qnnshots);
* the regression of the noisy cubic of Sec. 11.7.1 trained with PennyLane
  and evaluated with 1000 shots per point by Qiskit and by the QDK;
* Fig. A.qnn.

About two and a half minutes with everything installed; five seconds with
NumPy alone.
"""
import gc, os, sys, time, pathlib, warnings
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
warnings.filterwarnings("ignore")
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")
gc.disable()                # Qiskit's worker threads and the Q# interpreter, see frameworks_compared.py

import numpy as np
import qiskit_qnn, qdk_qnn, pennylane_qnn
from qnn_tutorial import (OwnQNN, N_QUBITS, L_CLASSIFIER, L_REGRESSOR, SHOTS, STEPS_CLASSIFIER,
                          STEPS_REGRESSOR, moons, cubic, train_classifier, train_regressor,
                          regression_errors, agreement, shot_accuracy)
from regression import target
from bookplot import savefig, scatter_classes, decision_regions, plt

FRAMEWORKS = [("own code", OwnQNN, True),
              ("Qiskit", getattr(qiskit_qnn, "QiskitQNN", None), qiskit_qnn.HAVE_QISKIT),
              ("QDK", getattr(qdk_qnn, "QdkQNN", None), qdk_qnn.HAVE_QDK),
              ("PennyLane", getattr(pennylane_qnn, "PennyLaneQNN", None), pennylane_qnn.HAVE_PENNYLANE)]
ACTIVE = [(name, cls) for name, cls, ok in FRAMEWORKS if ok]


if __name__ == "__main__":
    print("frameworks available:", ", ".join(name for name, _ in ACTIVE))
    for name, _, ok in FRAMEWORKS:
        if not ok:
            print(f"   {name} is not installed and is left out")
    A, y, At, yt, (scaler, Xtr, Xte) = moons()

    # ============================================================ training
    print(f"\n=== Two moons, n = {N_QUBITS}, L = {L_CLASSIFIER}: {STEPS_CLASSIFIER} Adam steps, parameter-shift gradients")
    print(f"{'':28s} {'max |df|':>9} {'max |dgrad|':>11} {'loss':>9} {'train':>6} {'test':>6} {'circuits':>9} {'seconds':>8}")
    models, histories = {}, {}
    for name, cls in ACTIVE:
        circuit = cls(N_QUBITS, L_CLASSIFIER)
        df, dg = agreement(circuit)
        circuit.n_circuits = 0
        t0 = time.perf_counter()
        clf = train_classifier(circuit)
        dt = time.perf_counter() - t0
        n_circ = circuit.n_circuits
        models[name], histories[name] = clf, clf.history
        print(f"{name:28s} {df:9.1e} {dg:11.1e} {clf.history[-1]:9.6f} {clf.score(A, y):6.3f} {clf.score(At, yt):6.3f} {n_circ:9d} {dt:8.1f}")
        assert np.abs(clf.history - histories["own code"]).max() < 1e-9
        gc.collect()
    ref = models["own code"]
    if pennylane_qnn.HAVE_PENNYLANE:
        t0 = time.perf_counter()
        params, hist = pennylane_qnn.train_native(A, y, L_CLASSIFIER, STEPS_CLASSIFIER, 0.1, 0)
        dt = time.perf_counter() - t0
        native = train_classifier(OwnQNN(), steps=0); native.params = params
        histories["PennyLane, autodiff"] = hist
        print(f"{'PennyLane, autodiff of loss':28s} {'':9s} {'':11s} {hist[-1]:9.6f} {native.score(A, y):6.3f} {native.score(At, yt):6.3f} "
              f"{STEPS_CLASSIFIER * len(A):9d} {dt:8.1f}")
        t0 = time.perf_counter()
        sampled = pennylane_qnn.PennyLaneQNN(shots=100, seed=1)
        noisy = train_classifier(sampled)
        dt = time.perf_counter() - t0
        exact = train_classifier(OwnQNN(), steps=0); exact.params = noisy.params
        histories["PennyLane, 100 shots"] = noisy.history
        print(f"{'PennyLane, 100 shots':28s} {'':9s} {'':11s} {noisy.history[-10:].mean():9.3f} {exact.score(A, y):6.3f} {exact.score(At, yt):6.3f} "
              f"{sampled.n_circuits:9d} {dt:8.1f}")
    if qiskit_qnn.HAVE_QISKIT:
        try:
            t0 = time.perf_counter()
            ml, network, losses = qiskit_qnn.machine_learning_classifier(ref.qnn.random_parameters(0))
            dt = time.perf_counter() - t0
            histories["qiskit-machine-learning, COBYLA"] = losses
            print(f"{'Qiskit ML, COBYLA (f only)':28s} {'':9s} {'':11s} {losses[-1]:9.4f} {ml.score(A, y):6.3f} {ml.score(At, yt):6.3f} "
                  f"{len(losses) * len(A):9d} {dt:8.1f}")
        except ImportError:
            print("   qiskit-machine-learning is not installed and is left out")
    gc.collect()

    # ============================================================ shots and noise
    print("\n=== The trained classifier measured with shots, all 100 points: accuracy (fraction of labels changed)")
    exact_acc = np.mean(ref.predict(np.vstack([A, At])) == np.concatenate([y, yt]))
    print(f"exact evaluation: {exact_acc:.2f}")
    print(f"{'':28s}" + "".join(f"{str(s) + ' shots':>16}" for s in SHOTS))
    for name, cls in ACTIVE:
        cells = ["{:.2f} ({:.2f})".format(*shot_accuracy(ref, cls, s, seed=3)) for s in SHOTS]
        print(f"{name:28s}" + "".join(f"{c:>16}" for c in cells))
    f_exact = ref.qnn.reference.forward(At, ref.params[:-2])
    if qiskit_qnn.HAVE_QISKIT:
        try:
            backend = qiskit_qnn.device_model(seed=3)
            acc = shot_accuracy(ref, qiskit_qnn.QiskitQNN, 1000, seed=3, backend=backend)
            f_noisy = qiskit_qnn.QiskitQNN(shots=1000, seed=5, backend=backend).forward(At, ref.params[:-2])
            print(f"{'Qiskit, fake_manila':28s}{'':16s}{'':16s}{'{:.2f} ({:.2f})'.format(*acc):>16}   "
                  f"f_noisy = kappa f, kappa = {f_noisy @ f_exact / (f_exact @ f_exact):.2f}")
        except ImportError:
            print("   device noise model skipped (qiskit-aer, qiskit-ibm-runtime)")
    if qdk_qnn.HAVE_QDK:
        for p in (0.01, 0.05, 0.10):
            noise = qdk_qnn.qsharp.DepolarizingNoise(p)
            acc = shot_accuracy(ref, qdk_qnn.QdkQNN, 1000, seed=3, noise=noise)
            f_noisy = qdk_qnn.QdkQNN(shots=1000, seed=5, noise=noise).forward(At, ref.params[:-2])
            print(f"{'QDK, depolarizing ' + format(p, '.2f'):28s}{'':16s}{'':16s}{'{:.2f} ({:.2f})'.format(*acc):>16}   "
                  f"f_noisy = kappa f, kappa = {f_noisy @ f_exact / (f_exact @ f_exact):.2f}")
    gc.collect()

    # ============================================================ regression
    print(f"\n=== The noisy cubic, n = {N_QUBITS}, L = {L_REGRESSOR}, {STEPS_REGRESSOR} Adam steps")
    enc, A_c, t_c, (x_tr, y_tr, x_te, y_te, mean, scale) = cubic()
    t0 = time.perf_counter()
    reg = train_regressor(OwnQNN(N_QUBITS, L_REGRESSOR))
    print("{:28s} loss {:.6f}, mean squared error {:.4f} (training) {:.4f} (test), {:.1f} s".format(
        "own code, parameter shift", reg.history[-1], *regression_errors(reg), time.perf_counter() - t0))
    if pennylane_qnn.HAVE_PENNYLANE:
        t0 = time.perf_counter()
        params, hist = pennylane_qnn.train_native(A_c, t_c, L_REGRESSOR, STEPS_REGRESSOR, 0.05, 1)
        dt = time.perf_counter() - t0
        native = train_regressor(OwnQNN(N_QUBITS, L_REGRESSOR), steps=0); native.params = params
        print("{:28s} loss {:.6f}, mean squared error {:.4f} (training) {:.4f} (test), {:.1f} s".format(
            "PennyLane, autodiff of loss", hist[-1], *regression_errors(native), dt))
        print(f"   largest difference of the two loss histories {np.abs(hist - reg.history).max():.1e}")
    x_grid = np.linspace(-1.9, 1.9, 20)
    measured = {}
    for name, cls in ACTIVE[1:3]:                          # Qiskit and the QDK: 1000 shots per point
        sampled = train_regressor(cls(N_QUBITS, L_REGRESSOR, shots=1000, seed=7), steps=0)
        sampled.params = reg.params
        measured[name] = scale * sampled.predict(enc(x_grid)) + mean
        exact = scale * reg.predict(enc(x_grid)) + mean
        rms = np.sqrt(np.mean((measured[name] - exact) ** 2))
        f_grid = reg.qnn.forward(enc(x_grid), reg.params[:-2])
        expected = abs(reg.params[-2]) * scale * np.sqrt(np.mean(1 - f_grid ** 2) / 1000)
        print(f"   the trained model with 1000 shots per point, {name}: rms deviation from the exact output {rms:.3f} "
              f"(a s_y sqrt(<1 - f^2> / 1000) = {expected:.3f} with a s_y = {abs(reg.params[-2]) * scale:.2f}; noise of the data 0.15)")
    gc.collect()

    # ============================================================ figure
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    ax = axes[0]
    styles = {"own code": dict(color="k", lw=2.5, alpha=0.35), "Qiskit": dict(color="tab:blue", ls="--"),
              "QDK": dict(color="tab:green", ls="-."), "PennyLane": dict(color="tab:red", ls=":"),
              "PennyLane, 100 shots": dict(color="tab:orange", lw=0.8),
              "qiskit-machine-learning, COBYLA": dict(color="tab:purple", lw=0.8)}
    for name, style in styles.items():
        if name in histories:
            ax.plot(np.arange(1, len(histories[name]) + 1), histories[name], label=name, **style)
    ax.set_xlabel("evaluation of the loss"); ax.set_ylabel("training loss"); ax.set_yscale("log")
    ax.legend(fontsize=7); ax.set_title("two moons: training", fontsize=10)
    ax = axes[1]
    xlim = (Xtr[:, 0].min() - 0.3, Xtr[:, 0].max() + 0.3); ylim = (Xtr[:, 1].min() - 0.3, Xtr[:, 1].max() + 0.3)
    decision_regions(ax, lambda G: ref.decision_function(scaler.transform(G)), xlim, ylim)
    scatter_classes(ax, Xtr, y)
    ax.scatter(Xte[:, 0], Xte[:, 1], marker="x", c=np.where(yt > 0, "tab:green", "tab:blue"), s=24)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"decision regions, test accuracy {ref.score(At, yt):.2f}", fontsize=10)
    ax = axes[2]
    xs = np.linspace(-2, 2, 300)
    ax.plot(x_tr, y_tr, ".", color="0.7", ms=4, label="training data")
    ax.plot(xs, target(xs), "k-", lw=1, label="$g(x)$")
    ax.plot(xs, scale * reg.predict(enc(xs)) + mean, "-", color="tab:red", label=f"QNN, $L={L_REGRESSOR}$, exact")
    for (name, values), marker, color in zip(measured.items(), ("o", "s"), ("tab:blue", "tab:green")):
        ax.plot(x_grid, values, marker, color=color, ms=4, mfc="none", label=f"{name}, 1000 shots")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.legend(fontsize=7); ax.set_title("noisy cubic: regression", fontsize=10)
    fig.tight_layout()
    if len(ACTIVE) == len(FRAMEWORKS):
        path = savefig(fig, "appendixA", "qnn")
        print("\nfigure written to", path.relative_to(path.parents[2]))
    else:                                  # do not replace the figure of the notes by an incomplete one
        plt.close(fig)
        print("\nfigure not rewritten: BookFigures/appendixA/qnn needs all four tool sets")
