"""Chapter 5.6.4. Compile a real MPS into elementary preparation gates.

Each right-canonical tensor is an isometry on a fresh physical site and
the active low bits of a persistent bond register. Column elimination
uses real plane rotations grouped by target bit. The inverse rotations
are uniformly controlled Ry gates, decomposed using a cyclic Gray code.

We intentionally keep full Gray cycles, including zero angles. The CNOT
counts are reproducible for a given bond profile. A specialized compiler
can exploit the sparsity, symmetries and possible cancellations.
"""
from pathlib import Path
import sys

import numpy as np

programs = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(programs / d) for d in ("common", "chapter3")]
from circuit import Circuit
from mps_tools import right_canonical, sequential
from orbital_order import adjacent_swaps, reorder_state, spin_order


def _bits(n):
    """Number of qubits needed for n labels, with none for a trivial bond."""
    return (int(n) - 1).bit_length()


def _multiplex_ry(circuit, controls, target, angles):
    """Apply Ry(angles[x]) for each big-endian control word x.

    Gray word g encodes which controls have flipped the target so far.
    Since X Ry(theta) X = Ry(-theta), the effective angle for word x is
    the sum of the rotation angles with signs (-1)^(x dot g). Inverting
    that sign matrix gives its transpose divided by the number of words.
    The last CNOT closes the cycle and restores the target's bit frame.
    """
    if not controls:
        circuit.ry(angles[0], target)
        return
    n = 1 << len(controls)
    gray = [j ^ (j >> 1) for j in range(n)]
    for g, following in zip(gray, gray[1:] + [0]):
        signs = [(-1)**bin(g & x).count("1") for x in range(n)]
        circuit.ry(np.dot(signs, angles) / n, target)
        changed = (g ^ following).bit_length() - 1
        circuit.cnot(controls[-1 - changed], target)


def _isometry(circuit, wires, columns):
    """Map |a> to columns[:,a] for the specified input labels.

    Rows are numbered in the order of wires, most significant first.
    For column a, process target bits j from low to high. The surviving
    rows already match a on the j lower bits. In each remaining pair,
    move the weight to the row with the desired bit of a. Never touch
    rows below index a, where columns 0,...,a-1 are already fixed.
    """
    M = columns.copy()
    rotations = []
    for a in range(M.shape[1]):
        for j in range(len(wires)):
            step = 1 << j
            low = a % step
            angles = np.zeros(len(M) // 2)
            for r in range(low, len(M), 2 * step):
                if r < a:
                    # Here bit j of a is 1. Its partner is already on the
                    # desired branch and row r belongs to a fixed column.
                    continue
                x, y = M[r, a], M[r + step, a]
                if x == 0 and y == 0:
                    continue
                # Ry(theta) rotates real coordinates by theta/2.
                u = np.arctan2(x, y) if a & step else -np.arctan2(y, x)
                c, s = np.cos(u), np.sin(u)
                pair = [r, r + step]
                M[pair, :] = np.array([[c, -s], [s, c]]) @ M[pair, :]
                # Delete target bit j from r to get the control word.
                angles[(r >> (j + 1))*step + low] = 2*u
            rotations.append((wires[-1 - j], angles))

    if not np.allclose(M, np.eye(*M.shape), atol=1.e-11, rtol=0):
        raise ArithmeticError("Local tensor did not reduce to a real isometry")
    # Undo elimination on the computer, one multiplexed rotation at a time.
    for target, angles in reversed(rotations):
        controls = [w for w in wires if w != target]
        _multiplex_ry(circuit, controls, target, -angles)


def preparation_circuit(cores, spin_major=False):
    """Return the elementary preparation circuit, including the bond wires.

    Physical sites are emitted left to right. For d=4, spin_major=True
    appends adjacent fermionic exchanges to convert (up,down) on each
    site to all up modes followed by all down modes, as in Chapter 5.
    Each exchange is SWAP times CZ, charged here as four CNOTs and two H.
    """
    tensors = right_canonical(cores)
    d = tensors[0].shape[1]
    if d != 1 << _bits(d) or (spin_major and d != 4):
        raise ValueError("Use qubit sites, with d=4 for spin-major conversion")
    if any(np.max(np.abs(A.imag)) > 1.e-13 for A in tensors):
        raise ValueError("This Ry synthesis requires real canonical tensors")
    width = _bits(d)
    physical = len(tensors) * width
    bond = _bits(max(A.shape[2] for A in tensors))
    circuit = Circuit(physical + bond)
    for i, A in enumerate(tensors):
        left, _, right = A.shape
        active = _bits(max(left, right))
        # The high bond bits are zero on entry and remain untouched.
        site = list(range(i*width, (i+1)*width))
        memory = list(range(circuit.n - active, circuit.n))
        V = np.zeros((d, 1 << active, left))
        V[:, :right, :] = A.real.transpose(1, 2, 0)
        _isometry(circuit, site + memory, V.reshape(-1, left))

    if spin_major:
        for k in adjacent_swaps(spin_order(len(tensors))):
            circuit.cnot(k, k+1).cnot(k+1, k).cnot(k, k+1)
            circuit.h(k+1).cnot(k, k+1).h(k+1)
    return circuit


def run_preparation(cores, spin_major=False):
    """Simulate, check and return (circuit, system vector, bond leakage).

    The returned vector is the unnormalized slice at bond label zero.
    Check its phase as well as the probability of any other final label.
    The full register simulation is intended for small examples only.
    """
    cores = list(cores)
    circuit = preparation_circuit(cores, spin_major)
    ref, ref_leak = sequential(cores)
    if spin_major:
        ref = reorder_state(ref, spin_order(len(cores)))
    amplitudes = circuit.run().psi.reshape(ref.size, -1)
    state = amplitudes[:, 0].copy()
    leak = float(np.linalg.norm(amplitudes[:, 1:])**2)
    if max(leak, ref_leak) > 1.e-20 or np.linalg.norm(state - ref) > 1.e-10:
        raise ArithmeticError("Preparation disagrees with the Chapter 3 isometries")
    return circuit, state, leak


def inverse_probability(circuit, state):
    """All-zero probability after reversing a preparation on a test state.

    The physical wires precede the virtual register. Initialize all unused
    low bits to zero, exactly as in run_preparation. The test state is an
    independently supplied input, not a fresh invocation of the loader.
    """
    from statevector import StateVector
    x = np.asarray(state, dtype=complex)
    size = 2**circuit.n
    if (x.ndim != 1 or x.size == 0 or size % x.size
            or not np.isclose(np.linalg.norm(x), 1., atol=1.e-10, rtol=0)):
        raise ValueError("supply a normalized physical vector fitting the circuit")
    full = np.zeros(size, complex)
    full[::size//x.size] = x
    out = circuit.inverse().run(StateVector(circuit.n, full))
    return float(abs(out.psi[0])**2)


def self_test():
    """Check every requested column, signs, padded bonds and fermionic order."""
    from mps_tools import from_vector, to_vector

    rng = np.random.default_rng(6)
    for q in range(1, 5):
        left = max(1, 2**(q-1)-1)
        Q, _ = np.linalg.qr(rng.normal(size=(2**q, left)))
        circuit = Circuit(q)
        _isometry(circuit, list(range(q)), Q)
        np.testing.assert_allclose(circuit.unitary()[:, :left], Q, atol=1.e-12)
        cnots = sum(bool(g.controls) for g in circuit.gates)
        assert cnots == (left*q*2**(q-1) if q > 1 else 0)
    for d, L, cap in [(2, 4, 3), (4, 3, 4)]:
        cores, _ = from_vector(rng.normal(size=d**L), d, cap)
        circuit, result, leak = run_preparation(cores, spin_major=(d == 4))
        ref = to_vector(cores)
        if d == 4:
            ref = reorder_state(ref, spin_order(L))
        assert leak < 1.e-20 and abs(abs(np.vdot(ref, result))**2 - 1) < 1.e-11
    # Even a global minus sign matters when verifying a column by amplitude.
    _, state, _ = run_preparation([np.array([[[-1.], [0.]]])])
    np.testing.assert_allclose(state, [-1., 0.], atol=1.e-13)


if __name__ == "__main__":
    self_test()
    print("MPS preparation checks passed")
