"""Appendix A, Sec. A.7.1: the Bell state and the pairing energy on an IBM
quantum computer, through Qiskit Runtime.

    python hardware_ibm.py                 # dry run: local simulation with the noise model of a device
    python hardware_ibm.py --device        # least busy real device of your account (uses quantum time)
    python hardware_ibm.py --device --backend ibm_torino

The dry run needs no account: a "fake backend" of qiskit-ibm-runtime carries
the coupling map, the native gates and a noise model built from calibration
data of a real processor, and the primitives run locally on the Aer simulator.
The code path is otherwise the one of a real job:

  1. choose a backend;
  2. transpile to its native gates and connectivity (an ISA circuit);
  3. run a primitive, SamplerV2 for counts or EstimatorV2 for expectation values;
  4. read the result.

For --device save your credentials once (API key and instance from the
dashboard of quantum.cloud.ibm.com):

    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(token="<API key>", instance="<instance CRN>", set_as_default=True)

The two jobs together use a few seconds of quantum time of the free Open Plan.
Needs:  pip install qiskit qiskit-aer qiskit-ibm-runtime.   Dry run: about five seconds.
"""
import sys, pathlib, argparse, warnings
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, EstimatorV2
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    HAVE_RUNTIME = True
except ImportError:
    HAVE_RUNTIME = False

# UCCD angles of the pairing model (two pairs on four levels, g = 1), Table A.pairing
THETA = [0.157889, 0.101736, 0.276095, 0.160279]


def choose_backend(device=False, name=None):
    if not device:
        return FakeManilaV2()                      # five qubits, local noise model
    service = QiskitRuntimeService()               # the saved default account
    if name is not None:
        return service.backend(name)
    return service.least_busy(min_num_qubits=5, operational=True, simulator=False)


def run_bell(backend, shots=1024):
    """Counts of the Bell state |Phi+> measured on `backend`."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa = pm.run(qc)                               # step 2: native gates, physical qubits
    job = SamplerV2(mode=backend).run([isa], shots=shots)      # step 3
    print(f"   job {job.job_id()} submitted to {backend.name}")
    return dict(sorted(job.result()[0].data.meas.get_counts().items()))     # step 4 (waits in the queue)


def run_pairing_energy(backend, shots=4096, resilience_level=1):
    """<H> of the UCCD circuit of the compact pairing model on `backend`."""
    from qiskit_pairing import hamiltonian_compact, ansatz_circuit
    H = hamiltonian_compact(4)
    qc = ansatz_circuit(4, 2).assign_parameters(THETA)
    pm = generate_preset_pass_manager(backend=backend, optimization_level=3)
    isa = pm.run(qc)
    two_qubit = sum(v for k, v in isa.count_ops().items() if k in ("cx", "cz", "ecr"))
    estimator = EstimatorV2(mode=backend, options={"default_shots": shots, "resilience_level": resilience_level})
    job = estimator.run([(isa, H.apply_layout(isa.layout))])   # the observable follows the qubit layout
    print(f"   job {job.job_id()} submitted to {backend.name}: {two_qubit} two-qubit gates, depth {isa.depth()}")
    pub = job.result()[0]
    return float(pub.data.evs), float(pub.data.stds)


if __name__ == "__main__":
    if not HAVE_RUNTIME:
        sys.exit("Qiskit Runtime is not installed: pip install qiskit qiskit-aer qiskit-ibm-runtime")
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", action="store_true", help="submit to a real IBM quantum computer")
    parser.add_argument("--backend", default=None, help="name of the device (default: the least busy one)")
    args = parser.parse_args()

    backend = choose_backend(args.device, args.backend)
    kind = "real device" if args.device else "local noise model, no account needed"
    print(f"backend: {backend.name}, {backend.num_qubits} qubits ({kind})")
    print(f"native gates: {sorted(backend.operation_names)}")

    print("\nBell state, 1024 shots")
    counts = run_bell(backend)
    print("   counts:", counts)
    wrong = sum(v for k, v in counts.items() if k not in ("00", "11")) / sum(counts.values())
    print(f"   fraction of shots outside 00 and 11: {wrong:.3f} (zero without noise)")

    print("\nPairing model, UCCD circuit of the compact encoding")
    E, err = run_pairing_energy(backend)
    print(f"   measured energy {E:.4f} +- {err:.4f}")
    print("   noiseless value 0.6370, reference determinant 1.0000, exact ground state 0.6355")
