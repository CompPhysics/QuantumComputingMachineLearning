"""Appendix A, Secs. A.6.5-A.6.7 and A.8.2: what the QDK programs for the pairing model share.

Four particles on four levels in the orbital encoding (eight qubits, g = 1):
the constants of the pipeline of chapter 7, the Q# source pairing_model.qs
loaded into interpreters for the three target profiles, the exact reference
from the programs of chapter 7, the angles of the pair ansatz, and the two
complete programs (an input state followed by two rodeo cycles) whose cost
is estimated in Sec. A.6.6.  Imported by qdk_pairing_isa.py, qdk_pairing_ec.py
and hardware_azure.py; running it prints the reference numbers (ten seconds).

Needs:  pip install qdk
"""
import os, re, sys, pathlib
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
K, N, G = 4, 4, 1.0                      # levels, particles, pairing strength
SIGMA, DT, MU_BUF = 4.0, 0.25, 0.6       # rodeo width, maximal Trotter step, buffer of the refinement path
# six cycle times |z|, z Gaussian of width sigma (the set of the QDK workshop notebook)
TIMES = [float(t) for t in np.abs(np.random.default_rng(7).normal(0.0, SIGMA, 6))]
HF_BITS = [1] * N + [0] * (2 * K - N)    # the Hartree-Fock determinant: the two lowest levels filled


def need_qdk():
    if not HAVE_QDK:
        sys.exit("The QDK is not installed: pip install qdk pandas")


def source(name="pairing_model.qs"):
    return (HERE / name).read_text()


def start():
    """The default interpreter (unrestricted profile, sparse simulator) with pairing_model.qs loaded."""
    need_qdk()
    qsharp.init()
    qsharp.eval(source())
    return qdk.code


def context(profile, name="pairing_model.qs"):
    """A second interpreter for a target profile: 'Base' (gates, then measurements)
    or 'Adaptive_RI' (mid-circuit measurement and reset)."""
    ctx = qdk.Context(target_profile=getattr(qsharp.TargetProfile, profile))
    ctx.eval(source(name))
    return ctx


class Reference:
    """Exact numbers from the programs of chapter 7, in the four-particle sector."""

    def __init__(self):
        from trotter_pipeline import PairingSplit
        self.split = PairingSplit(K, N, G)
        self.sector = np.array(self.split.basis.states)        # basis-state indices, qubit 0 = most significant bit
        self.H = self.split.H
        evals, evecs = np.linalg.eigh(self.H)
        self.evals, self.E0, self.ground = evals, float(evals[0]), evecs[:, 0]
        self.hf = np.zeros(len(self.sector))
        self.hf[self.split.basis.position[0b11110000]] = 1.0


def uccd_angles():
    """The four angles of the pair ansatz from the variational calculation of own_pairing.py."""
    from own_pairing import vqe_pairing
    energy, theta, _, _ = vqe_pairing(K, N // 2, G, "orbital", "uccd")
    return [float(t) for t in theta], float(energy)


def complete_programs(code, theta, E0):
    """The two programs of Table A.qdkestimates: an input state and two rodeo cycles."""
    T2 = TIMES[1:3]
    return {"pair ansatz + 2 rodeo cycles": (code.AnsatzAndFilter, (theta, T2, float(E0), DT, G)),
            "refinement (T=30) + 2 rodeo cycles": (code.RefineAndFilter, (30.0, 80, MU_BUF, T2, float(E0), DT, G))}


def qir_calls(qir):
    """Counter of the quantum instructions called in a QIR program."""
    return Counter(re.findall(r"call void @__quantum__qis__(\w+?)__(?:body|adj)", str(qir)))


def as_bits(results):
    return [int(r == qsharp.Result.One) for r in results]


def seniority_zero(bits):
    """Four particles and no broken pair: what the pairing force conserves."""
    return sum(bits) == N and all(bits[2 * p] == bits[2 * p + 1] for p in range(K))


if __name__ == "__main__":
    need_qdk()
    from importlib.metadata import version
    ref = Reference()
    theta, E_uccd = uccd_angles()
    print("qdk", version("qdk"))
    print(f"sector dimension {len(ref.sector)}, E0 = {ref.E0:.6f}, overlap of the Hartree-Fock determinant "
          f"{abs(ref.ground @ ref.hf) ** 2:.4f}")
    print("angles of the pair ansatz:", np.round(theta, 6), f"energy {E_uccd:.6f}")
    print("cycle times:", np.round(TIMES, 3))
    code = start()
    for label, (op, args) in complete_programs(code, theta, ref.E0).items():
        lc = qsharp.logical_counts(op, *args)
        print(f"{label:36s} {lc['numQubits']} qubits, {lc['rotationCount']} rotations, rotation depth {lc['rotationDepth']}")
