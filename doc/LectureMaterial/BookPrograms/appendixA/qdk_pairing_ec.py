"""Appendix A, Sec. A.6.7: error detection for the pairing model with the QDK.

A qodec (package qodec) is the description of an executable error-correction
protocol: a code, a logical instruction set and, for every instruction, a
gadget, the physical circuit with its parity checks.  This program builds
one for the pairing model with the [[4,2,2]] code C4, one block per level,
and runs the Hartree-Fock determinant of four particles on four levels
through it:

1. the code: distance, and what the operators of the model are in it
   (Table A.c4);
2. a baseline protocol from qdk.ec, its audit and its gadget distances;
3. the protocol used here: a stabilizer measurement with two ancillas that
   check each other, preparations with a flag qubit, and the pair operator
   x_all as a new logical instruction (Table A.c4gadgets); saved as
   azure_submission/c4_pairing_qodec/qodec.yaml;
4. the logical program EncodedHF of pairing_logical_c4.qs, compiled to QIR
   and expanded into gadgets by qdk.simulation.run_qir;
5. the same program with circuit noise, read in five ways: without encoding,
   with the symmetries of the model as a filter, with error detection, with
   both, and with the default decoder (Table A.c4noise, Fig. A.c4detection);
6. what the instruction set of the qodec lacks for the circuits of
   Sec. A.6.5.

Needs:  pip install "qdk[ec]"   (qdk >= 1.34 with qodec; Python 3.11 or later).
About two minutes, nearly all of it in part 5.
"""
import re, sys, time
from collections import Counter
import numpy as np

from qdk_pairing_setup import (need_qdk, start, context, HERE, K, N, HF_BITS, as_bits, seniority_zero)

QODEC_DIR = HERE / "azure_submission" / "c4_pairing_qodec"
# Reichardt's stabilizer measurement of C4: eight CNOT gates, two ancillas (qubits 4 and 5) that check each other
SYNDROME = "R 4 5\nH 4\nCX 4 0\nCX 2 5\nCX 0 5\nCX 1 5\nCX 4 2\nCX 4 3\nCX 4 1\nCX 3 5\nH 4\nM 4 5\n"
# encoding circuit with one flag qubit (qubit 4), for |00> and, followed by four Hadamard gates, for |++>
PREPARATION = "R 0 1 2 3 4\nH 0\nCX 0 4\nCX 0 1\nCX 0 2\nCX 0 3\nCX 0 4\n"


def c4_code():
    """The [[4,2,2]] code with the two logical qubits assigned to the two spin states of a level."""
    import qodec
    return qodec.Code("C4",
                      stabilizers=["X_0 X_1 X_2 X_3", "Z_0 Z_1 Z_2 Z_3"],
                      x=["X_0 X_1", "X_0 X_2"],            # logical X of (p, up) and of (p, down)
                      z=["Z_0 Z_2", "Z_0 Z_1"])            # logical Z of (p, up) and of (p, down)


def gadget_distances(protocol):
    """Smallest number of circuit faults that changes the logical action of a gadget unnoticed."""
    from qdk import ec
    return {name: ec.GadgetProfile(gadget).distance().value for name, gadget in sorted(protocol.layers[0].gadgets.items())}


def with_pair_operator(protocol):
    """Add the logical instruction x_all (X on both logical qubits) and a physical X to a C4 qodec.
    Instruction and gadget are written into the YAML form of the qodec, its exchange format."""
    import qodec
    text = protocol.dumps()
    anchors = ("  - mnemonic: cx_all\n", "  - mnemonic: M\n", "      syndrome: syndrome.gadget.yaml\n")
    assert all(text.count(anchor) == 1 for anchor in anchors)
    text = text.replace(anchors[0], '''  - mnemonic: x_all
    description: Pauli X on both logical qubits, the pair creation or removal of a level.
    in: [C4]
    out: [C4]
    action:
    - pauli: X_0 X_1
''' + anchors[0])
    text = text.replace(anchors[1], '''  - mnemonic: X
    description: Pauli X.
    in: [qubit]
    out: [qubit]
    action:
    - pauli: X_0
''' + anchors[1])
    text = text.replace(anchors[2], anchors[2] + "      x_all: x_all.gadget.yaml\n")
    text += '''---
x_all.gadget.yaml:
  implements: C4.isa.yaml#x_all
  circuit:
    instruction_set: stim.isa.yaml
    source: |
      X 1 2
    format: stim
  in:
  - C4: [0, 1, 2, 3]
  out:
  - C4: [0, 1, 2, 3]
'''
    return qodec.Qodec.loads(text)


def pairing_qodec(baseline):
    """The protocol of Sec. A.6.7 from the baseline: every gadget of distance two, and the pair operator."""
    from qdk import ec
    protocol = with_pair_operator(baseline)
    gadgets = protocol.layers[0].gadgets
    gadgets["syndrome"].circuit.source = SYNDROME
    gadgets["syndrome"] = ec.filled(gadgets["syndrome"])           # derive the parity checks of the new circuit
    for name, suffix in {"prepare_z_all": "M 4\n", "prepare_x_all": "H 0 1 2 3\nM 4\n"}.items():
        gadget = gadgets[name]
        gadget.implements.flags = ["reject"]                       # the flag is returned to the program
        gadget.circuit.source = PREPARATION + suffix
        gadget.readouts = [{"reject": ["circuit.readouts[0]"]}]
        gadgets[name] = ec.filled(gadget)
    protocol = ec.filled(protocol)                                 # the checks of the new x_all gadget
    protocol.name = "C4-pairing"
    protocol.description = ("C4, one block per level of the pairing model: bare-css/v1 with self-checking stabilizer "
                            "measurement, flagged preparations and the pair operator x_all.")
    return protocol


def build_protocol():
    """Baseline and final qodec; the final one is audited and has distance two in every gadget."""
    from qdk import ec
    baseline = ec.build_qodec(c4_code(), strategy="bare-css/v1", strict=False)
    protocol = pairing_qodec(baseline)
    report = ec.audit(protocol)
    assert not report.errors and not report.warnings
    return baseline, protocol


def physical_operations(source):
    """Number of physical operations of a gadget circuit (a two-qubit gate counts once)."""
    return sum(len(targets) // 2 if name in ("CX", "CZ") else len(targets)
               for name, *targets in (line.split() for line in source.strip().splitlines()))


def noise_model(p):
    """A depolarizing error after every H, CX and X gate and a bit flip after every reset."""
    from qdk.simulation import NoiseConfig
    noise = NoiseConfig()
    for gate in (noise.h, noise.cx, noise.x):
        gate.set_depolarizing(p)
    noise.mresetz.x = p
    return noise


def encoded_run(qir, protocol, p, decoder, shots, seed):
    """Occupations of the accepted shots of an encoded program: no failed decoding and no raised flag."""
    from qdk import qsharp
    from qdk.simulation import run_qir
    runs = run_qir(str(qir), qodec=protocol, shots=shots, seed=seed, noise=noise_model(p), type="stabilizer",
                   decoder=decoder, on_shot_failure="discard")
    return [as_bits(occ) for flags, occ in runs if qsharp.Result.One not in flags]


if __name__ == "__main__":
    need_qdk()
    try:
        import qodec
        from qdk import ec, qsharp
        from qdk.simulation import run_qir, decoders
    except ImportError as err:
        sys.exit(f'the error-correction tools are not installed (pip install "qdk[ec]"): {err}')
    from importlib.metadata import version
    print("qdk", version("qdk"), "| qodec", version("qodec"))
    t_start = time.time()

    # ================================================================ 1. the code
    print("\n=== 1. The code C4 and the operators of the pairing model (Table A.c4)")
    c4 = c4_code()
    profile = ec.CodeProfile(c4)
    distance = profile.distance()
    print(f"C4 is a [[{profile.length}, {profile.logical_qubit_count}, {distance.value}]] code; stabilizers "
          f"{profile.stabilizers}, logical X {profile.x}, logical Z {profile.z}")
    print(f"an undetected error of minimal weight: {distance.witness.product} (syndrome "
          f"{sorted(profile.syndrome_of(distance.witness.product))})")
    for label, operator in [("pair creation or removal", "X_1 X_2"), ("seniority parity of the level", "Z_1 Z_2"),
                            ("a single bit flip", "X_0"), ("a single phase flip", "Z_3"), ("a single Y error", "Y_2")]:
        pauli = ec.Pauli(operator)
        effect = f"logical operator {profile.logical_effect_of(pauli)}" if profile.is_logical(pauli) else \
                 f"detected, syndrome {sorted(profile.syndrome_of(pauli))}"
        print(f"   {operator:8s} {label:30s} {effect}")
    assert distance.value == 2 and str(profile.logical_effect_of(ec.Pauli("X_1 X_2"))) == "XX"
    assert str(profile.logical_effect_of(ec.Pauli("Z_1 Z_2"))) == "ZZ"

    # ================================================================ 2. baseline
    print("\n=== 2. A baseline protocol from qdk.ec")
    baseline = ec.build_qodec(c4, strategy="bare-css/v1", strict=False)
    print("logical instructions :", ", ".join(baseline.layers[0].instruction_set.instructions))
    print("physical instructions:", ", ".join(baseline.layers[1].instruction_set.instructions))
    print("omitted by the builder:", ", ".join(baseline.metadata["qdk.ec"]["build"]["omitted"]))
    print(ec.audit(baseline))
    d_base = gadget_distances(baseline)
    print("gadget distances:", d_base)

    # ================================================================ 3. our protocol
    print("\n=== 3. The protocol for the pairing model (Table A.c4gadgets)")
    protocol = pairing_qodec(baseline)
    report = ec.audit(protocol)
    print(report)
    assert not report.errors and not report.warnings
    pair_gadget = ec.GadgetProfile(protocol.layers[0].gadgets["x_all"])
    assert pair_gadget.action.is_equivalent_to(pair_gadget.objective)
    print("x_all: the circuit X 1 2 acts on the logical operators as",
          str(pair_gadget.action).replace("mapping:\n", "").replace("\n", ","))
    d_ours = gadget_distances(protocol)
    print(f"{'gadget':16s} {'baseline':>9} {'ours':>5} {'physical operations':>20}")
    for name, gadget in sorted(protocol.layers[0].gadgets.items()):
        print(f"{name:16s} {str(d_base.get(name, '-')):>9} {d_ours[name]:5d} {physical_operations(gadget.circuit.source):20d}")
    assert set(d_ours.values()) == {2}
    QODEC_DIR.mkdir(parents=True, exist_ok=True)
    saved = protocol.save(str(QODEC_DIR), single_file=True)
    assert qodec.Qodec.load(saved) == protocol
    print(f"saved and reloaded: {str(saved).replace(str(HERE) + '/', '')} ({len(open(saved).read())} characters)")

    # ================================================================ 4. the logical program
    print("\n=== 4. The encoded Hartree-Fock determinant")
    logical = context("Adaptive_RI", "pairing_logical_c4.qs")          # one Qubit is one C4 block
    adaptive = context("Adaptive_RI")
    encoded_hf = logical.compile(logical.code.EncodedHF, K, N // 2, 1)
    physical_hf = adaptive.compile(adaptive.code.SampleHF)
    calls = Counter(re.findall(r"call \w+ @(\w+)\(", str(encoded_hf)))
    print("logical calls of EncodedHF:", ", ".join(f"{calls[name]} {name}" for name in
                                                   ("prepare_z_all", "x_all", "syndrome", "measure_z_all")))
    n_ops = sum(calls[name] * physical_operations(g.circuit.source) for name, g in protocol.layers[0].gadgets.items())
    n_plain = len(re.findall(r"call void @__quantum__qis__\w+\(", str(physical_hf)))
    print(f"physical operations: {n_ops} in the encoded program (four data qubits per level and one or two ancillas "
          f"per gadget), {n_plain} in the unencoded one")
    ONE = qsharp.Result.One
    shots = 200
    noiseless = run_qir(str(encoded_hf), qodec=protocol, shots=shots, seed=1, type="stabilizer")
    assert len(noiseless) == shots and all(as_bits(occ) == HF_BITS and ONE not in flags for flags, occ in noiseless)
    print(f"without noise: {shots} of {shots} shots return the determinant", "".join(map(str, HF_BITS)), "and no flag")

    # ================================================================ 5. noise
    shots = 10000
    print(f"\n=== 5. Circuit noise of strength p, {shots} shots per point (Table A.c4noise)")
    columns = ["unencoded", "symmetry filter", "detection", "detection + symmetry filter", "default decoder"]
    wrong = lambda runs: sum(bits != HF_BITS for bits in runs)
    sweep, t0 = [], time.time()
    for p in (1e-3, 3e-3, 1e-2, 3e-2):
        plain = [as_bits(shot) for shot in run_qir(str(physical_hf), shots=shots, seed=11, noise=noise_model(p), type="stabilizer")]
        kept = [bits for bits in plain if seniority_zero(bits)]
        detected = encoded_run(encoded_hf, protocol, p, decoders.prepare_frame_decoder, shots, 11)   # infers no faults
        corrected = encoded_run(encoded_hf, protocol, p, None, shots, 11)                             # minimum-weight guess
        both = [bits for bits in detected if seniority_zero(bits)]
        sweep.append({"p": p, "unencoded": (wrong(plain), shots), "symmetry filter": (wrong(kept), len(kept)),
                      "detection": (wrong(detected), len(detected)), "default decoder": (wrong(corrected), len(corrected)),
                      "detection + symmetry filter": (wrong(both), len(both))})
    print(f"({time.time() - t0:.0f} s)  entries: wrong determinants / accepted shots")
    print(f"{'p':>6} " + "".join(f"{c:>29s}" for c in columns))
    for row in sweep:
        print(f"{row['p']:6.0e} " + "".join(f"{f'{row[c][0]} / {row[c][1]}':>29s}" for c in columns))
    print("fraction of shots kept:")
    for row in sweep:
        print(f"{row['p']:6.0e} " + "".join(f"{row[c][1] / shots:>29.3f}" for c in columns))
    for row in sweep:
        if row["detection"][0] and row["unencoded"][0]:
            gain = (row["unencoded"][0] / shots) / (row["detection"][0] / row["detection"][1])
            print(f"   p = {row['p']:.0e}: error among accepted shots reduced by a factor {gain:.1f} by detection")
    assert all(row["symmetry filter"][0] == 0 for row in sweep)

    # ================================================================ 6. what is missing
    print("\n=== 6. The instruction set of the qodec against the needs of the pair ansatz")
    print("logical instructions of the C4 qodec  :", ", ".join(protocol.layers[0].instruction_set.instructions))
    try:
        from qdk_pairing_isa import isa_trace, isa_counts
        from qdk_pairing_setup import uccd_angles
        code = start()
        print("instructions the pair ansatz requires :", ", ".join(sorted(isa_counts(isa_trace(code.SampleAnsatz, (uccd_angles()[0],))))))
    except ImportError as err:
        print("trace of the pair ansatz skipped:", err)
    print("action classes of the qodec data model:", ", ".join(qodec.actions.__all__))

    # ================================================================ figure
    from bookplot import savefig, plt
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    P = np.array([row["p"] for row in sweep])
    for c, style in zip(columns, ["k^-", "C2D-", "C0o-", "C0o:", "C3s-"]):
        bad, kept = np.array([row[c][0] for row in sweep]), np.array([row[c][1] for row in sweep])
        rate = np.where(bad > 0, bad, 1) / kept                     # no event: the bound 1 / accepted shots
        seen = bad > 0
        axes[0].loglog(P, rate, style, lw=1, ms=5, mfc="none", label=c)
        axes[0].loglog(P[seen], rate[seen], style[:-1], ms=5)       # filled symbols where events were observed
        axes[1].semilogx(P, kept / shots, style, lw=1, ms=5, label=c)
    axes[0].loglog(P, P, "--", color="gray", lw=0.8)
    axes[0].text(P[0] * 1.15, P[0] * 1.5, "$p$", color="gray", fontsize=9)
    axes[0].set_xlabel("physical error rate $p$"); axes[0].set_ylabel("wrong determinants among accepted shots")
    axes[0].grid(alpha=0.3, which="both")
    axes[1].set_xlabel("physical error rate $p$"); axes[1].set_ylabel("fraction of shots kept")
    axes[1].grid(alpha=0.3, which="both"); axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    print("figure written to", savefig(fig, "appendixA", "c4detection"))
    print(f"({time.time() - t_start:.0f} s)")
