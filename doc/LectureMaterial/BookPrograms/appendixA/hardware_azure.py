"""Appendix A, Sec. A.7.2: Q# programs on the quantum computers of Azure Quantum.

    python hardware_azure.py                              # dry run: compile to QIR, simulate locally
    python hardware_azure.py --submit --target ionq.simulator
    python hardware_azure.py --submit --target <a hardware target of your workspace>

A device accepts a program in the Quantum Intermediate Representation (QIR).
The dry run needs no account: it compiles the two programs below for the
base profile (gates followed by measurements, no classical feedback), prints
what would be sent, and runs them on the local simulator with noise.

  * BellPair()                 basics.qs
  * SampleCompactUCCD(theta)   pairing_compact.qs: the UCCD circuit of the
                               pairing model, measured in the computational basis

For --submit you need an Azure subscription with a Quantum workspace.  Copy
the resource ID and the location of the workspace from its overview page in
the Azure portal into the environment variables AZURE_QUANTUM_RESOURCE_ID and
AZURE_QUANTUM_LOCATION; the first connection opens a browser window for the
login.  Providers bill hardware targets per job; their simulators are a good
first target.  The --submit path follows the documented interface of the
qdk.azure module and could not be exercised when this program was written.

Needs:  pip install "qdk[azure]".   Dry run: a few seconds.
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
    else:
        from qdk.azure import Workspace
        workspace = Workspace(resource_id=os.environ["AZURE_QUANTUM_RESOURCE_ID"],
                              location=os.environ["AZURE_QUANTUM_LOCATION"])
        print("\ntargets of the workspace:")
        for t in workspace.get_targets():
            print("  ", t.name, "| average queue time", t.average_queue_time, "s")
        target = workspace.get_targets(args.target)
        for label, qir in programs.items():
            job = target.submit(input_data=qir, name=f"FYS5419 appendix A: {label}", shots=args.shots)
            print(f"\n{label}: job {job.id} submitted to {args.target}")
            result = job.get_results()                         # waits until the job has finished
            print("   result:", result)
