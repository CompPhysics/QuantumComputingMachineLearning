"""Appendix A, Sec. A.6: VQE for the pairing model with the Microsoft QDK
(qdk 1.34): the circuits are Q# operations, the optimizer is the notes'.

* the ansatz in both encodings as Q# -- ``CompactAnsatz`` of
  pairing_compact.qs (one qubit per level) and ``PairLadder`` of
  pairing_model.qs (one qubit per spin-orbital, the file of the QDK workshop);
* the energy from the simulator state, minimized with BFGS and the four-term
  parameter-shift rule (Table A.pairing);
* the circuits compiled to QIR for the base profile and their native gates
  counted (Table A.pairinggates);
* the energy of the optimized compact circuit from shots in three measurement
  settings, without noise and with the simulator's depolarizing noise
  (Table A.pairingnoise).

Needs:  pip install qdk.   About half a minute; the shots dominate.
"""
import os, re, sys, pathlib
from collections import Counter
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")

import numpy as np
from optimize import minimize
from tutorial_models import pairing_compact, pairing_orbital, sector_ground, E_PAIRING_L2, E_UCCD_L4
from own_pairing import pair_list, G_VALUES

try:
    import qdk
    from qdk import qsharp
    HAVE_QDK = True
except ImportError:
    HAVE_QDK = False

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = ("pairing_model.qs", "pairing_compact.qs")
_state = {}


def load():
    """The default interpreter (simulator) with both Q# files loaded."""
    if "sim" not in _state:
        qsharp.init()
        for name in SOURCES:
            qsharp.eval((HERE / name).read_text())
        _state["sim"] = True


def base_profile():
    """A second interpreter context that compiles for the QIR base profile
    (a flat list of gates followed by measurements, what most devices accept)."""
    if "base" not in _state:
        ctx = qdk.Context(target_profile=qsharp.TargetProfile.Base)
        for name in SOURCES:
            ctx.eval((HERE / name).read_text())
        _state["base"] = ctx
    return _state["base"]


def ansatz_state(theta, pairs, n_pairs, L, encoding):
    """State vector of the Q# ansatz, qubit 0 = most significant bit."""
    op = qdk.code.DumpCompactAnsatz if encoding == "compact" else qdk.code.DumpPairLadder
    shot = qsharp.run(op, 1, [float(t) for t in theta], pairs, n_pairs, L, save_events=True)[0]
    return np.array(shot["dumps"][0].as_dense_state())


SHIFTS = [(2 * mu - 1) * np.pi / 4 for mu in range(1, 5)]
WEIGHTS = [(-1) ** (mu - 1) / (8 * np.sin((2 * mu - 1) * np.pi / 8) ** 2) for mu in range(1, 5)]


def vqe_pairing(L=4, n_pairs=2, g=1.0, encoding="compact", ansatz="uccd"):
    """Returns (energy, angles, number of energy evaluations, overlap with the exact ground state)."""
    load()
    H = pairing_compact(L, g) if encoding == "compact" else pairing_orbital(L, g)
    Hmat = H.matrix()
    pairs = pair_list(L, n_pairs, ansatz)
    count = [0]

    def energy(theta):
        count[0] += 1
        psi = ansatz_state(theta, pairs, n_pairs, L, encoding)
        return float(np.real(np.vdot(psi, Hmat @ psi)))

    def gradient(theta):                       # four-term rule, Eq. (6.generalshift)
        g_ = np.zeros(len(theta))
        for k in range(len(theta)):
            for s, w in zip(SHIFTS, WEIGHTS):
                shifted = np.array(theta, dtype=float); shifted[k] += s
                g_[k] += w * energy(shifted)
        return g_

    theta, E, _ = minimize(energy, np.zeros(len(pairs)), grad=gradient)
    _, exact = sector_ground(H, n_pairs if encoding == "compact" else 2 * n_pairs)
    return E, theta, count[0], abs(np.vdot(exact, ansatz_state(theta, pairs, n_pairs, L, encoding))) ** 2


def qir_gates(program, *args):
    """Native-gate counts of the base-profile QIR of a complete Q# program.
    cnot_eq counts a two-qubit Pauli rotation as two CNOTs."""
    ctx = base_profile()
    qir = str(ctx.compile(getattr(ctx.code, program), *args))
    c = Counter(re.findall(r"call void @__quantum__qis__(\w+?)__(?:body|adj)", qir))
    c["two_qubit_rotations"] = c["rxx"] + c["ryy"] + c["rzz"]
    c["cnot_eq"] = c["cx"] + c["cz"] + 2 * c["two_qubit_rotations"]
    return c


def energy_from_shots(H, theta, pairs, n_pairs, shots, noise=None, seed=11):
    """<H> of the compact ansatz from three measurement settings (all qubits
    in the Z, X or Y basis), `shots` runs of the Q# program each.  Every shot
    gives one value of the part of H that the setting measures; the standard
    error is that of the mean over shots, summed in quadrature."""
    load()
    kwargs = {} if noise is None else {"noise": noise}
    E = float(np.real(H.terms.get("I" * H.n, 0.0)))
    var = 0.0
    for k, (letter, basis) in enumerate((("Z", qsharp.Pauli.Z), ("X", qsharp.Pauli.X), ("Y", qsharp.Pauli.Y))):
        runs = qsharp.run(qdk.code.MeasureCompactBasis, shots, [float(t) for t in theta], pairs, n_pairs, H.n,
                          basis, seed=seed + 100003 * k, **kwargs)
        signs = np.array([[1.0 if r == qsharp.Result.Zero else -1.0 for r in shot] for shot in runs])
        per_shot = np.zeros(shots)
        for label, c in H.terms.items():
            support = [q for q, ch in enumerate(label) if ch != "I"]
            if support and all(label[q] == letter for q in support):
                per_shot += np.real(c) * np.prod(signs[:, support], axis=1)
        E += per_shot.mean()
        var += per_shot.var(ddof=1) / shots
    return float(E), float(np.sqrt(var))


def sampled_energies(theta):
    """The energy of the UCCD circuit (compact encoding, four levels) from
    shots, without noise and with depolarizing noise of strength p after every
    gate.  Returns rows (label, E, standard error)."""
    H = pairing_compact(4)
    pairs = pair_list(4, 2, "uccd")
    rows = []
    for shots in (1000, 20000):
        E, err = energy_from_shots(H, theta, pairs, 2, shots)
        rows.append((f"QDK, {shots} shots per setting, no noise", E, err))
    for p in (1e-3, 1e-2):
        E, err = energy_from_shots(H, theta, pairs, 2, 20000, noise=qsharp.DepolarizingNoise(p))
        rows.append((f"QDK, 20000 shots per setting, depolarizing noise p = {p:g}", E, err))
    return rows


if __name__ == "__main__":
    if not HAVE_QDK:
        sys.exit("The QDK is not installed: pip install qdk")
    from importlib.metadata import version
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print("qdk", version("qdk"))
    load()

    print("\n=== The pair-transfer gate of the compact encoding as the QDK draws it")
    print(qsharp.circuit("{ use qs = Qubit[2]; X(qs[0]); PairTransfer(0.2318, 0, 1, qs); }"))
    U = np.array(qsharp.dump_operation("qs => PairTransfer(0.3, 0, 1, qs)", 2))
    assert np.allclose(U[:, 2], [0, np.sin(0.3), np.cos(0.3), 0], atol=1e-6)      # |10> -> cos|10> + sin|01>
    print("PairTransfer(theta)|10> = cos(theta)|10> + sin(theta)|01>, Eq. (3.pairstate): checked")

    print("\n=== One pair on two levels")
    E, theta, n_eval, overlap = vqe_pairing(2, 1)
    print(f"E = {E:.6f}  (exact {E_PAIRING_L2:.6f}), theta = {theta[0]:.4f}, {n_eval} energy evaluations")
    assert abs(E - E_PAIRING_L2) < 1e-9

    print("\n=== Two pairs on four levels, g = 1")
    print(f"{'encoding':>8} {'qubits':>6} {'ansatz':>22} {'param.':>6} {'E_VQE':>12} {'error':>9} {'overlap':>9} {'eval.':>6}")
    results = {}
    exact = sector_ground(pairing_compact(4), 2)[0]
    for encoding, qubits in (("compact", 4), ("orbital", 8)):
        for ansatz, name in (("uccd", "4 pair excitations"), ("all", "6 pair transfers")):
            E, theta, n_eval, overlap = vqe_pairing(4, 2, 1.0, encoding, ansatz)
            results[encoding, ansatz] = (E, theta)
            print(f"{encoding:>8} {qubits:6d} {name:>22} {len(theta):6d} {E:12.8f} {abs(E - exact):9.1e} {overlap:9.6f} {n_eval:6d}")
    assert abs(results["compact", "uccd"][0] - E_UCCD_L4) < 1e-8 and abs(results["orbital", "uccd"][0] - E_UCCD_L4) < 1e-8
    assert abs(results["compact", "all"][0] - exact) < 1e-8 and abs(results["orbital", "all"][0] - exact) < 1e-8
    print("UCCD angles:", results["compact", "uccd"][1])

    print("\n=== Native gates of the base-profile QIR")
    t4 = [float(t) for t in results["compact", "uccd"][1]]
    t6 = [float(t) for t in results["compact", "all"][1]]
    print(f"{'encoding':>8} {'ansatz':>22} {'CNOT':>5} {'Rxx/Ryy/Rzz':>12} {'CNOT-equivalents':>17}")
    for encoding, ansatz, name, program, args in (
            ("compact", "uccd", "4 pair excitations", "SampleCompactUCCD", t4),
            ("compact", "all", "6 pair transfers", "SampleCompactAll", t6),
            ("orbital", "uccd", "4 pair excitations", "SampleAnsatz", t4),
            ("orbital", "all", "6 pair transfers", "SampleAllTransfers", t6)):
        c = qir_gates(program, args)
        print(f"{encoding:>8} {name:>22} {c['cx']:5d} {c['two_qubit_rotations']:12d} {c['cnot_eq']:17d}")

    print("\n=== Against the pairing strength g (compact encoding)")
    print(f"{'g':>5} {'exact':>11} {'UCCD':>11} {'six transfers':>14}")
    for g in G_VALUES:
        x = sector_ground(pairing_compact(4, g), 2)[0]
        E4 = vqe_pairing(4, 2, g, "compact", "uccd")[0]
        E6 = vqe_pairing(4, 2, g, "compact", "all")[0]
        print(f"{g:5.2f} {x:11.6f} {E4:11.6f} {E6:14.6f}")
        assert E4 >= x - 1e-9 and abs(E6 - x) < 1e-8

    print("\n=== The optimized UCCD circuit (compact encoding) from shots, without and with depolarizing noise")
    print(f"exact expectation value {results['compact', 'uccd'][0]:.5f}")
    for label, E, err in sampled_energies(t4):
        print(f"{label:58s} {E:9.5f} +- {err:.5f}")
