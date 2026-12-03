"""Appendix A, Sec. A.6.4: the three implementations side by side.

Runs the same calculations with the notes' own simulator, with Qiskit and
with the QDK (whichever are installed) and collects

* the Bell-state counts and the two small VQE problems at lambda = 1;
* the pairing model, two pairs on four levels at g = 1, in both encodings and
  with both circuits: energies, numbers of energy evaluations and wall times
  (Table A.pairing);
* the two-qubit gate counts that each tool chain reports for the four circuits
  (Table A.pairinggates);
* the energy of the optimized circuit as a device would return it, with shots
  and with noise (Table A.pairingnoise, Fig. A.pairing).

About two minutes with all three installed; a few seconds with NumPy alone.
"""
import gc, sys, time, pathlib, warnings
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
warnings.filterwarnings("ignore")

# Qiskit and the QDK in one process: the objects of the Q# interpreter must be
# released on the thread that created them, while Qiskit's primitives run their
# jobs in worker threads.  A garbage collection that happens to start in such a
# thread prints "... is unsendable, but is being dropped on another thread".
# We therefore switch the automatic collector off and collect in the main
# thread between the sections.
gc.disable()

import numpy as np
import own_basics, own_pairing
import qiskit_basics, qiskit_pairing
import qdk_basics, qdk_pairing
from tutorial_models import two_level_exact, two_qubit, pairing_compact, sector_ground
from bookplot import savefig, plt

FRAMEWORKS = [("own code", own_basics, own_pairing, True),
              ("Qiskit", qiskit_basics, qiskit_pairing, qiskit_basics.HAVE_QISKIT),
              ("QDK", qdk_basics, qdk_pairing, qdk_basics.HAVE_QDK)]
ACTIVE = [(name, basics, pairing) for name, basics, pairing, ok in FRAMEWORKS if ok]
CASES = [("compact", "uccd"), ("compact", "all"), ("orbital", "uccd"), ("orbital", "all")]
NAMES = {"uccd": "4 pair excitations", "all": "6 pair transfers"}


def timed(f, *args, **kw):
    t0 = time.perf_counter()
    out = f(*args, **kw)
    return out, time.perf_counter() - t0


if __name__ == "__main__":
    print("frameworks available:", ", ".join(name for name, _, _ in ACTIVE))
    for name, _, _, ok in FRAMEWORKS:
        if not ok:
            print(f"   {name} is not installed and is left out")

    # ======================================================== the small examples
    print("\n=== Bell state, 1000 shots, and the two small VQE problems at lambda = 1")
    x1, x2 = two_level_exact(1.0), np.linalg.eigvalsh(two_qubit(1.0).matrix())[0]
    print(f"{'':10s} {'counts 00 / 11':>15} {'E (2x2)':>11} {'eval.':>6} {'E (4x4)':>11} {'eval.':>6} {'seconds':>8}")
    for name, basics, _ in ACTIVE:
        counts = basics.bell_counts(1000)
        (E1, _, n1), t1 = timed(basics.vqe_two_level, 1.0)
        (E2, _, n2), t2 = timed(basics.vqe_two_qubit, 1.0)
        print(f"{name:10s} {counts.get('00', 0):7d} / {counts.get('11', 0):3d} {E1:11.6f} {n1:6d} {E2:11.6f} {n2:6d} {t1 + t2:8.2f}")
        assert abs(E1 - x1) < 1e-8 and abs(E2 - x2) < 1e-8
    print(f"{'exact':10s} {'':>15} {x1:11.6f} {'':6s} {x2:11.6f}")

    gc.collect()
    # ======================================================== pairing, g = 1
    print("\n=== Pairing model, two pairs on four levels, g = 1")
    exact = sector_ground(pairing_compact(4), 2)[0]
    print(f"exact ground-state energy {exact:.8f}")
    print(f"{'':10s} {'encoding':>8} {'ansatz':>20} {'E_VQE':>12} {'error':>9} {'eval.':>6} {'seconds':>8}")
    theta_uccd = {}
    for name, _, pairing in ACTIVE:
        for encoding, ansatz in CASES:
            (E, theta, n_eval, overlap), t = timed(pairing.vqe_pairing, 4, 2, 1.0, encoding, ansatz)
            if (encoding, ansatz) == ("compact", "uccd"):
                theta_uccd[name] = theta
            print(f"{name:10s} {encoding:>8} {NAMES[ansatz]:>20} {E:12.8f} {abs(E - exact):9.1e} {n_eval:6d} {t:8.2f}")
    angles = np.array(list(theta_uccd.values()))
    print(f"UCCD angles agree between the frameworks to {np.abs(angles - angles[0]).max():.1e}")
    assert np.abs(angles - angles[0]).max() < 1e-5

    gc.collect()
    # ======================================================== gate counts
    print("\n=== Two-qubit gates of the four circuits")
    print(f"{'encoding':>8} {'ansatz':>20} {'rule 2(w-1)':>12}", end="")
    have_qiskit, have_qdk = qiskit_basics.HAVE_QISKIT, qdk_basics.HAVE_QDK
    if have_qdk:
        print(f" {'QDK QIR: CNOT + rotations (CNOT-eq.)':>37}", end="")
    if have_qiskit:
        print(f" {'Qiskit level 0':>15} {'Qiskit level 3':>15}", end="")
    print()
    programs = {("compact", "uccd"): "SampleCompactUCCD", ("compact", "all"): "SampleCompactAll",
                ("orbital", "uccd"): "SampleAnsatz", ("orbital", "all"): "SampleAllTransfers"}
    for encoding, ansatz in CASES:
        print(f"{encoding:>8} {NAMES[ansatz]:>20} {own_pairing.cnot_count(4, 2, encoding, ansatz):12d}", end="")
        if have_qdk:
            c = qdk_pairing.qir_gates(programs[encoding, ansatz], [0.1] * (4 if ansatz == "uccd" else 6))
            print(f" {c['cx']:16d} + {c['two_qubit_rotations']:3d} ({c['cnot_eq']:3d})      ", end="")
        if have_qiskit:
            print(f" {qiskit_pairing.cnot_count(4, 2, encoding, ansatz, 0)[0]:15d} {qiskit_pairing.cnot_count(4, 2, encoding, ansatz, 3)[0]:15d}", end="")
        print()

    gc.collect()
    # ======================================================== shots and noise
    print("\n=== The UCCD energy (compact encoding) as a device would return it")
    theta = theta_uccd["own code"]
    E_uccd = own_pairing.vqe_pairing(4, 2, 1.0, "compact", "uccd")[0]
    print(f"{'exact expectation value of the circuit':58s} {E_uccd:9.5f}")
    rows = []
    if have_qiskit:
        try:
            gc.collect()
            rows += qiskit_pairing.sampled_energies(theta)
        except ImportError:
            print("   qiskit-aer or qiskit-ibm-runtime is not installed: the Qiskit rows are left out")
    if have_qdk:
        rows += qdk_pairing.sampled_energies([float(t) for t in theta])
    for label, E, err in rows:
        print(f"{label:58s} {E:9.5f}" + (f" +- {err:.5f}" if err else ""))

    gc.collect()
    # ======================================================== figure
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.1]})
    g_fine = np.linspace(0.2, 1.5, 53)
    E_fine = np.array([sector_ground(pairing_compact(4, g), 2)[0] for g in g_fine])
    E_ref = 2.0 - g_fine                                    # the reference determinant |1100>
    a.plot(g_fine, E_fine - E_ref, "-", color="0.4", label="exact")
    markers = {"own code": ("o", "C0", 9), "Qiskit": ("s", "C1", 6), "QDK": ("^", "C3", 4)}
    for name, _, pairing in ACTIVE:
        m, col, size = markers[name]
        Ec = [pairing.vqe_pairing(4, 2, g, "compact", "uccd")[0] - (2.0 - g) for g in own_pairing.G_VALUES]
        a.plot(own_pairing.G_VALUES, Ec, m, color=col, ms=size, mfc="none" if name == "own code" else col, label=f"UCCD, {name}")
    a.set_xlabel("pairing strength $g$"); a.set_ylabel("correlation energy"); a.legend(frameon=False)
    if rows:
        short = [label.replace(" shots per group of strings", " shots").replace(" shots per setting", " shots")
                 .replace(" noise model", "").replace("depolarizing noise ", "").replace(", no noise", "")
                 .replace("fake_manila (14 CNOT)", "5-qubit model").replace("fake_torino (11 CZ)", "133-qubit model")
                 .replace("no mitigation", "raw").replace("readout mitigation", "mitigated") for label, _, _ in rows]
        y = np.arange(len(rows))[::-1]
        b.errorbar([E for _, E, _ in rows], y, xerr=[err or 0.0 for _, _, err in rows], fmt="o", color="C3", ms=4, capsize=2)
        b.set_yticks(y); b.set_yticklabels(short, fontsize=9)
        for x, style in ((E_uccd, "-"), (1.0, ":"), (exact, "--")):
            b.axvline(x, color="0.4", ls=style, lw=0.8)
        b.set_xlabel("measured energy")
    fig.tight_layout()
    if len(ACTIVE) == len(FRAMEWORKS) and rows:
        path = savefig(fig, "appendixA", "pairing")
        print("\nfigure written to", path.relative_to(path.parents[2]))
    else:                                  # do not replace the figure of the notes by an incomplete one
        plt.close(fig)
        print("\nfigure not rewritten: BookFigures/appendixA/pairing needs all three tool sets")
