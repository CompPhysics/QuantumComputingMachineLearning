"""Chapter 8, Sec. 8.8: three ways of loading a classical data vector into
a qubit register, Eqs. (8-basis), (8-angle) and (8-amplitude).

    basis encoding      an integer (or bit string) becomes a basis state
    angle encoding      one feature per qubit, as a rotation angle
    amplitude encoding  the normalized vector becomes the amplitudes

The script prints a basis state and two encodings of one vector, counts the
qubits each needs for d features (Fig. 8-qubitcount) and shows why angle
encoding needs its inputs rescaled: the encoded state is periodic in the
feature (Fig. 8-periodic).  Only the shared state-vector simulator of
common/ is used.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from statevector import StateVector


def basis_encoding(k, n_qubits):
    """|k> for the integer k written with n_qubits bits, Eq. (8-basis)."""
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 1:
        raise ValueError("register width must be positive")
    if not isinstance(k, (int, np.integer)) or not 0 <= k < (1 << int(n_qubits)):
        raise ValueError("integer does not fit the requested register")
    return StateVector.from_bits(format(k, f"0{n_qubits}b"))


def angle_encoding(x, rotation="Y"):
    """(x) R(x_i)|0>: one rotation per feature, Eq. (8-angle)."""
    if rotation not in ("X", "Y", "Z"):
        raise ValueError("rotation must be X, Y or Z")
    sv = StateVector(len(x))
    for q, xq in enumerate(x):
        if rotation == "Y":
            sv.ry(xq, q)
        elif rotation == "X":
            sv.rx(xq, q)
        else:
            sv.h(q); sv.rz(xq, q)
    return sv


def amplitude_encoding(x):
    """sum_k x_k |k> / ||x||, padded with zeros to 2^n amplitudes, Eq. (8-amplitude)."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or not np.any(x):
        raise ValueError("amplitude encoding needs a nonzero finite vector")
    n = max(1, (len(x)-1).bit_length())
    amp = np.zeros(2 ** n)
    amp[:len(x)] = x / np.max(abs(x))  # avoid overflow before normalization
    return StateVector(n, amp)


def qubits_needed(d, precision_bits=8):
    """Number of qubits for d features in the three encodings."""
    if d < 1 or precision_bits < 1:
        raise ValueError("feature count and precision must be positive")
    return {f"basis ({precision_bits} bits per feature)": precision_bits * d,
            "angle": d,
            "amplitude": max(1, int(np.ceil(np.log2(d))))}


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from bookplot import savefig

    x = np.array([0.3, 1.2, 2.0, 0.7])
    print("data vector x =", x)
    print("basis encoding of k = 5 on 3 qubits:   ", basis_encoding(5, 3))
    print("angle encoding (R_y), 4 qubits:         ", angle_encoding(x))
    amp = amplitude_encoding(x)
    print("amplitude encoding, 2 qubits:           ", amp)
    assert np.allclose(amp.psi.real, x / np.linalg.norm(x))
    # the angle-encoded state is a product state: its kernel factorizes
    xp = x + 0.4
    overlap = abs(angle_encoding(x).overlap(angle_encoding(xp))) ** 2
    assert np.isclose(overlap, np.prod(np.cos((x - xp) / 2) ** 2))
    print(f"|<phi(x)|phi(x')>|^2 for the angle encoding = {overlap:.4f} = prod_i cos^2((x_i-x'_i)/2)")

    # Equal probabilities for vectors differing by a nonzero scalar.
    assert np.isclose(abs(amp.overlap(amplitude_encoding(-3*x))), 1.)
    for axis in ("X", "Y", "Z"):
        shifted = angle_encoding(x + 2*np.pi, axis)
        assert np.isclose(abs(angle_encoding(x, axis).overlap(shifted)), 1.)

    # Fig. 8-qubitcount
    ds = np.array([2, 4, 8, 16, 64, 256, 1024, 4096])
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for name, style in (("basis (8 bits per feature)", "s-"), ("angle", "o-"), ("amplitude", "^-")):
        ax.loglog(ds, [qubits_needed(d)[name] for d in ds], style, label=name)
    ax.set_xlabel("number of features $d$"); ax.set_ylabel("qubits")
    ax.legend(); ax.grid(True, which="both", alpha=0.3)
    savefig(fig, 8, "qubitcount")

    # Fig. 8-periodic: one feature, one qubit, R_y(x)|0> = cos(x/2)|0> + sin(x/2)|1>
    xs = np.linspace(-2 * np.pi, 4 * np.pi, 400)
    p1 = np.sin(xs / 2) ** 2
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.plot(xs, p1, label="$P(1) = \\sin^2(x/2)$")
    ax.axvspan(0, np.pi, color="tab:green", alpha=0.15, label="rescaled inputs $x\\in[0,\\pi]$")
    ax.set_xlabel("feature value $x$"); ax.set_ylabel("$P(\\mathrm{qubit}=1)$")
    ax.legend(loc="upper right", fontsize=8)
    savefig(fig, 8, "periodic")
    print("figures qubitcount and periodic written")
