"""Chapter 2, Sec. 2.9: superdense coding and quantum teleportation.

Both protocols are run on the state-vector simulator with the Circuit class
of Sec. 2.8.  Superdense coding (Fig. 2.superdense) sends two classical bits
with one qubit; the program checks all four messages.  Teleportation
(Fig. 2.teleport) transfers an unknown qubit state with a Bell pair and two
classical bits; the program checks that Bob's qubit equals Alice's original
state for random inputs and all four measurement outcomes (Eq. 2.telecorr).
Runs in a second.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from statevector import StateVector
from circuit import Circuit
from density_matrix import DensityMatrix


# ------------------------------------------------------- superdense coding
def superdense_encode(bits):
    """Alice's local operation on her half of |Phi+> for the message b1 b2."""
    ops = {"00": G.I, "01": G.X, "10": G.Z, "11": G.Z @ G.X}
    return ops[bits]


def superdense_coding(bits):
    """Returns the bit string Bob reads out; should equal `bits`."""
    c = Circuit(2).h(0).cnot(0, 1)             # shared Bell pair, qubit 0 with Alice
    sv = c.run()
    sv.apply(superdense_encode(bits), 0)       # Alice encodes and sends qubit 0
    sv.cnot(0, 1).h(0)                         # Bob decodes with the inverse Bell circuit
    return sv.measure_all(np.random.default_rng(0))


# ------------------------------------------------------------ teleportation
def teleport(psi, rng=None, *, outcomes=None):
    """Teleport the single-qubit state psi from qubit 0 (Alice) to qubit 2 (Bob).

    Qubits 1 and 2 hold the Bell pair.  Returns Bob's density matrix and the
    two classical bits Alice sent. Optional outcomes=(m0,m1) selects a
    branch explicitly for verification; it does not make measurement deterministic.
    """
    psi = np.asarray(psi, dtype=complex)
    if psi.shape != (2,) or not np.all(np.isfinite(psi)) or not np.isclose(np.vdot(psi, psi), 1):
        raise ValueError("Expected a normalized finite single-qubit state")
    if outcomes is not None and (len(outcomes) != 2 or any(m not in (0, 1) for m in outcomes)):
        raise ValueError("Expected two measurement bits")
    forced = (None, None) if outcomes is None else tuple(int(m) for m in outcomes)
    rng = np.random.default_rng() if rng is None else rng
    sv = StateVector.product(psi, [1, 0], [1, 0])
    sv.h(1).cnot(1, 2)                         # Bell pair between Alice (1) and Bob (2)
    sv.cnot(0, 1).h(0)                         # Alice's Bell measurement, first the basis change
    m0, _ = sv.measure(0, rng=rng, outcome=forced[0])
    m1, _ = sv.measure(1, rng=rng, outcome=forced[1])
    if m1:                                     # classical corrections, Eq. (2.telecorr)
        sv.x(2)
    if m0:
        sv.z(2)
    rho_bob = DensityMatrix.from_state(sv).partial_trace(2)
    return rho_bob, (m0, m1)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print("superdense coding:")
    for bits in ("00", "01", "10", "11"):
        got = superdense_coding(bits)
        print(f"  Alice sends {bits} -> Bob reads {got}")
        assert got == bits
    print("\nteleportation:")
    rng = np.random.default_rng(5)
    counts = {}
    for trial in range(200):
        v = rng.normal(size=2) + 1j * rng.normal(size=2); v /= np.linalg.norm(v)
        for m0 in (0, 1):
            for m1 in (0, 1):
                rho_forced, bits_forced = teleport(v, outcomes=(m0, m1))
                assert bits_forced == (m0, m1)
                assert np.allclose(rho_forced.rho, np.outer(v, v.conj()))
        # Verify pre-correction amplitudes, including the phase in the 11 branch.
        before = StateVector.product(v, [1, 0], [1, 0]).h(1).cnot(1, 2).cnot(0, 1).h(0)
        branches = before.psi.reshape(4, 2)
        for index, (m0, m1) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            uncorrected = np.linalg.matrix_power(G.X, m1) @ np.linalg.matrix_power(G.Z, m0) @ v
            correction = np.linalg.matrix_power(G.Z, m0) @ np.linalg.matrix_power(G.X, m1)
            assert np.allclose(branches[index], uncorrected / 2)
            assert np.allclose(correction @ (2 * branches[index]), v)
        assert np.allclose(DensityMatrix.from_state(before).partial_trace(2).rho, G.I / 2)
        rho_bob, bits = teleport(v, rng)
        counts[bits] = counts.get(bits, 0) + 1
        assert np.allclose(rho_bob.rho, np.outer(v, v.conj())), "teleportation failed"
    print("  All 800 forced branches passed, including exact correction phases and Bob's unconditioned I/2 state")
    print("  200 random states teleported exactly; outcomes of Alice's measurement:", dict(sorted(counts.items())))
    # a specific example for the text
    v = np.array([np.cos(0.6), np.exp(0.9j) * np.sin(0.6)])
    rho_bob, bits = teleport(v, np.random.default_rng(1))
    print("  input state", v, "-> Alice's bits", bits, "-> Bob's Bloch vector", rho_bob.bloch_vector())
    circ = Circuit(3).h(1).cnot(1, 2).cnot(0, 1).h(0)
    print("\nteleportation circuit before the measurements:\n" + circ.draw())
