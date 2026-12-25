"""Appendix A, Sec. A.8.2: Q# programs on the quantum computers of Azure Quantum.

    python hardware_azure.py                              # dry run: compile to QIR, simulate locally
    python hardware_azure.py --submit --target ionq.simulator
    python hardware_azure.py --submit --target <a hardware target of your workspace>
    python hardware_azure.py --submit --target <target> --job pair-ansatz

A device accepts a program in the Quantum Intermediate Representation (QIR).
The dry run needs no account: it compiles the two programs below for the
base profile (gates followed by measurements, no classical feedback), prints
what would be sent, and runs them on the local simulator with noise.

  * BellPair()                 basics.qs
  * SampleCompactUCCD(theta)   pairing_compact.qs: the UCCD circuit of the
                               pairing model, measured in the computational basis

The dry run also prepares three programs of the pairing model in the orbital
encoding (four particles on four levels, pairing_model.qs) and stores them
in azure_submission/, each validated before it is written (Table A.azurejobs):

  * pair-ansatz           base profile, 8 qubits, 192 CNOT-equivalents
  * hf-one-rodeo-cycle    adaptive profile (mid-circuit measurement), 9 qubits
  * encoded-hf-c4         the logical program of Sec. A.6.7; a qubit is a C4
                          block, and the qodec written by qdk_pairing_ec.py
                          is its specification

The gate counts of the stored QIR are compared with the traces of the
resource estimator, and the stored files are executed on the local simulator
and compared with the exact numbers of chapter 7.  With --job one of the
three is submitted in place of the two programs above.

For --submit you need an Azure subscription with a Quantum workspace.  Copy
the resource ID and the location of the workspace from its overview page in
the Azure portal into the environment variables AZURE_QUANTUM_RESOURCE_ID and
AZURE_QUANTUM_LOCATION (az login, or the browser window that the first
connection opens, authenticates).  The QIR profile of the target must match
the program: a base-profile target for the pair ansatz, an adaptive-profile
target for the rodeo cycle.  Providers bill hardware targets per job; their simulators are a good
first target.  The --submit path follows the documented interface of the
qdk.azure module and could not be exercised when this program was written.

Needs:  pip install "qdk[azure]"  (and "qdk[ec]" for the encoded program).
Dry run: twenty seconds.
"""
import os, re, sys, pathlib, argparse
from collections import Counter
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")

import numpy as np

try:
    import qdk
    from qdk import qsharp
    HAVE_QDK = True
except ImportError:
    HAVE_QDK = False

HERE = pathlib.Path(__file__).resolve().parent
THETA = [0.157889, 0.101736, 0.276095, 0.160279]          # UCCD angles, Table A.pairing


def compile_programs():
    """QIR of the two programs for the base profile."""
    ctx = qdk.Context(target_profile=qsharp.TargetProfile.Base)
    for name in ("basics.qs", "pairing_model.qs", "pairing_compact.qs"):
        ctx.eval((HERE / name).read_text())
    return {"Bell pair": ctx.compile(ctx.code.BellPair),
            "pairing UCCD": ctx.compile(ctx.code.SampleCompactUCCD, THETA)}


def prepare_pairing_jobs(shots=4000, seed=5):
    """Compile the three pairing programs, check them and store them in azure_submission/.
    Returns {name: {"program", "profile", "file", "qubits", "results", "calls"}}."""
    from qdk.simulation import run_qir
    from qdk.qre.application import QIRApplication
    from qdk_pairing_setup import context, Reference, uccd_angles, as_bits, seniority_zero, HF_BITS, DT, G, K, N
    from qdk_pairing_isa import isa_counts
    from rodeo import RodeoFilter
    ref = Reference()
    theta, _ = uccd_angles()
    base, adaptive = context("Base"), context("Adaptive_RI")
    folder = HERE / "azure_submission"
    folder.mkdir(exist_ok=True)
    jobs = {"pair-ansatz": {"program": base.compile(base.code.SampleAnsatz, theta), "profile": "Base",
                            "file": "pair_ansatz.base.ll"},
            "hf-one-rodeo-cycle": {"program": adaptive.compile(adaptive.code.HFAndFilter, [DT], ref.E0, DT, G),
                                   "profile": "Adaptive_RI", "file": "hf_one_rodeo_cycle.adaptive_ri.ll"}}
    try:
        from qdk_pairing_ec import build_protocol, QODEC_DIR
        import qodec
        _, protocol = build_protocol()
        QODEC_DIR.mkdir(parents=True, exist_ok=True)
        saved = protocol.save(str(QODEC_DIR), single_file=True)
        logical = context("Adaptive_RI", "pairing_logical_c4.qs")
        jobs["encoded-hf-c4"] = {"program": logical.compile(logical.code.EncodedHF, K, N // 2, 1),
                                 "profile": "Adaptive_RI + C4 qodec", "file": "encoded_hf_c4.adaptive_ri.ll"}
    except ImportError as err:
        print(f'   (the encoded program is skipped: pip install "qdk[ec]"; {err})')
    print(f"   {'job':20s} {'target profile':24s} {'qubits':>6} {'results':>7}   calls in the QIR")
    for name, job in jobs.items():
        qir = str(job["program"])
        (folder / job["file"]).write_text(qir)
        job["qubits"], job["results"] = (int(re.search(rf'"required_num_{what}"="(\d+)"', qir).group(1))
                                         for what in ("qubits", "results"))
        calls = Counter(re.findall(r"call \w+ @(?:__quantum__qis__)?(\w+?)(?:__body|__adj)?\(", qir))
        job["calls"] = Counter({c: n for c, n in calls.items() if not c.startswith("__quantum__rt")})
        print(f"   {name:20s} {job['profile']:24s} {job['qubits']:6d} {job['results']:7d}   "
              + ", ".join(f"{n} {c}" for c, n in job["calls"].most_common()))
    # the gate counts of the stored QIR are those of chapter 7
    c = isa_counts(QIRApplication(str(jobs["pair-ansatz"]["program"])).get_trace())
    assert c["CNOT"] + 2 * c["RZZ"] == 192
    c = isa_counts(QIRApplication(str(jobs["hf-one-rodeo-cycle"]["program"])).get_trace())
    assert c["CNOT"] == 2 * 416                              # one second-order step: two controlled first-order steps
    print(f"   gate counts: pair ansatz 192 CNOT-equivalents, one rodeo cycle {c['CNOT']} CNOT and {c['RZ']} RZ")
    # the stored files, executed on the local simulator, against the exact numbers
    samples = run_qir((folder / "pair_ansatz.base.ll").read_text(), shots=shots, seed=seed, type="cpu")
    p_hf = sum(as_bits(shot) == HF_BITS for shot in samples) / shots
    split = ref.split
    qsharp.init(); qsharp.eval((HERE / "pairing_model.qs").read_text())      # the ansatz state, for the exact weight
    amp = np.array(qsharp.run(qdk.code.DumpPairLadder, 1, theta, [(0, 2), (0, 3), (1, 2), (1, 3)], 2, 4,
                              save_events=True)[0]["dumps"][0].as_dense_state())
    p_exact = abs(amp[0b11110000]) ** 2
    paired = sum(seniority_zero(as_bits(shot)) for shot in samples) / shots
    print(f"   pair_ansatz.base.ll, {shots} shots: weight of the Hartree-Fock determinant {p_hf:.3f} "
          f"(state {p_exact:.3f}), fraction with four particles in pairs {paired:.3f}")
    assert abs(p_hf - p_exact) < 4 * np.sqrt(p_exact * (1 - p_exact) / shots) and paired == 1.0
    samples = run_qir((folder / "hf_one_rodeo_cycle.adaptive_ri.ll").read_text(), shots=shots, seed=seed, type="cpu")
    accepted = sum(shot[0] == qsharp.Result.Zero for shot in samples) / shots
    _, A_one = RodeoFilter(ref.H, sigma=4.0, evolution=split.evolution(DT)).cycle(ref.hf.astype(complex), DT, ref.E0)
    print(f"   hf_one_rodeo_cycle.adaptive_ri.ll, {shots} shots: acceptance {accepted:.3f} (exact {A_one:.3f})")
    assert abs(accepted - A_one) < 4 * np.sqrt(A_one * (1 - A_one) / shots)
    if "encoded-hf-c4" in jobs:
        samples = run_qir((folder / "encoded_hf_c4.adaptive_ri.ll").read_text(), qodec=qodec.Qodec.load(saved),
                          shots=200, seed=seed, type="stabilizer")
        assert all(as_bits(occ) == HF_BITS for _, occ in samples)
        print("   encoded_hf_c4.adaptive_ri.ll with the saved qodec, 200 shots: all return the Hartree-Fock determinant")
    return jobs


def counts_of(shots_list):
    c = Counter("".join("1" if r == qsharp.Result.One else "0" for r in shot) for shot in shots_list)
    return dict(sorted(c.items()))


def pair_occupations(counts):
    """Mean number of pairs on each level from bit-string counts (qubit p = level p)."""
    total = sum(counts.values())
    return [sum(v for k, v in counts.items() if k[p] == "1") / total for p in range(4)]


if __name__ == "__main__":
    if not HAVE_QDK:
        sys.exit('The QDK is not installed: pip install "qdk[azure]"')
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--submit", action="store_true", help="submit to Azure Quantum")
    parser.add_argument("--target", default="ionq.simulator", help="target name in your workspace")
    parser.add_argument("--shots", type=int, default=500)
    parser.add_argument("--job", default="", help="submit one of the prepared pairing programs: pair-ansatz, "
                                                  "hf-one-rodeo-cycle or encoded-hf-c4")
    args = parser.parse_args()

    programs = compile_programs()
    print("QIR for the base profile:")
    for label, qir in programs.items():
        gates = Counter(re.findall(r"call void @__quantum__qis__(\w+?)__(?:body|adj)", str(qir)))
        print(f"   {label:13s} {len(str(qir).splitlines()):4d} lines of QIR, gates {dict(gates)}")

    if not args.submit:
        print(f"\ndry run on the local simulator, {args.shots} shots, depolarizing noise 0.005 per gate")
        qsharp.init()
        for name in ("basics.qs", "pairing_model.qs", "pairing_compact.qs"):
            qsharp.eval((HERE / name).read_text())
        noise = qsharp.DepolarizingNoise(0.005)
        bell = counts_of(qsharp.run(qdk.code.BellPair, args.shots, noise=noise, seed=1))
        print("   Bell pair:", bell)
        uccd = counts_of(qsharp.run(qdk.code.SampleCompactUCCD, args.shots, THETA, noise=noise, seed=1))
        print("   pairing UCCD, pairs per level:", np.round(pair_occupations(uccd), 3))
        ideal = counts_of(qsharp.run(qdk.code.SampleCompactUCCD, 20000, THETA, seed=1))
        print("   without noise (20000 shots):  ", np.round(pair_occupations(ideal), 3))
        print("\nthe pairing model in the orbital encoding, prepared in azure_submission/ (nothing is sent):")
        prepare_pairing_jobs()
    else:
        from qdk.azure import Workspace
        workspace = Workspace(resource_id=os.environ["AZURE_QUANTUM_RESOURCE_ID"],
                              location=os.environ["AZURE_QUANTUM_LOCATION"])
        print("\ntargets of the workspace:")
        for t in workspace.get_targets():
            print("  ", t.name, "| average queue time", t.average_queue_time, "s")
        target = workspace.get_targets(args.target)
        if args.job:                                       # one of the validated pairing programs
            job = prepare_pairing_jobs()[args.job]
            programs = {f"pairing {args.job} ({job['profile']} profile, {job['qubits']} qubits)": job["program"]}
        for label, qir in programs.items():
            job = target.submit(input_data=qir, name=f"FYS5419 appendix A: {label}", shots=args.shots)
            print(f"\n{label}: job {job.id} submitted to {args.target}")
            result = job.get_results()                         # waits until the job has finished
            print("   result:", result)
