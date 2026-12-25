"""Chapter 4, Sec. 4.8: energies from a time series of the Loschmidt amplitude.

The amplitude g(t) = <psi| exp(-iHt) |psi> = sum_j p_j exp(-i E_j t) is
measured with one ancilla by the Hadamard test (Fig. 4.hadamard, Eq.
4.hadamard): the real and the imaginary part are the biases of two
single-qubit measurements.  A windowed Fourier sum of K samples
(Eq. 4.fouriersum) has a contribution p_j at E_j. Other levels may
shift a maximum or mask a weak line. Peak selection uses no eigenvalues.

The program does this for the Lipkin model on four qubits (one qubit per
doublet, Eq. 3.lipkinlevel) and the reference state |0000>:

* the Hadamard test on the five-qubit register against the directly
  computed amplitude;
* peak positions and heights from the exact amplitudes, from amplitudes
  estimated with a finite number of shots, and from a second-order
  product formula with two step lengths (Table 4.spectrum, Fig. 4.spectrum);
* the shift of the peaks under Trotterization against the eigenvalues of the
  effective Hamiltonian of the step.

About five seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from statevector import StateVector
from pauli import PauliSum
from models import LipkinModel
from mapped_models import lipkin_level_encoding
from product_formulas import ProductFormula, propagator, effective_hamiltonian
from bookplot import savefig, plt


def hadamard_test(U, psi, part="real"):
    """Probability of reading 0 on the ancilla (qubit 0) of the Hadamard test.

    H on the ancilla, controlled-U on the system, S^dagger on the ancilla for
    the imaginary part, H, measurement.  P(0) = (1 + Re g)/2 or (1 + Im g)/2
    with g = <psi|U|psi>, Eq. (4.hadamard)."""
    if part not in ("real", "imag"):
        raise ValueError("part must be 'real' or 'imag'")
    n = int(np.log2(len(psi)))
    sv = StateVector(n + 1, np.kron([1.0, 0.0], psi))
    sv.h(0)
    d = len(psi)
    cU = np.block([[np.eye(d), np.zeros((d, d))], [np.zeros((d, d)), U]])      # |0><0| x 1 + |1><1| x U
    sv.apply(cU, list(range(n + 1)))
    if part == "imag":
        sv.apply(G.S.conj().T, 0)
    sv.h(0)
    return sv.marginal(0)[0]


def amplitudes(step, psi, K):
    """g(k tau) = <psi| step^k |psi> for k = 0, ..., K-1."""
    g = np.zeros(K, dtype=complex)
    phi = psi.astype(complex)
    for k in range(K):
        g[k] = np.vdot(psi, phi)
        phi = step @ phi
    return g


def sampled(g, shots, rng):
    """Estimates of g from `shots` Hadamard tests for each real and imaginary part."""
    g = np.asarray(g)
    if not np.all(np.isfinite(g)) or np.any(np.abs(g) > 1 + 1e-10):
        raise ValueError("Loschmidt amplitudes must be finite and bounded by one")
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer")
    # Admit tiny norm drift from a long sequence of unitary multiplications.
    re = 2 * rng.binomial(shots, np.clip((1 + g.real) / 2, 0, 1)) / shots - 1
    im = 2 * rng.binomial(shots, np.clip((1 + g.imag) / 2, 0, 1)) / shots - 1
    return re + 1j * im


def fourier_sum(g, tau, energies):
    """F(E) = sum_k w_k g(k tau) exp(i E k tau) / sum_k w_k with a Hann window, Eq. (4.fouriersum)."""
    K = len(g)
    k = np.arange(K)
    w = np.sin(np.pi * (k + 0.5) / K) ** 2
    return (np.exp(1j * np.outer(energies, k * tau)) @ (w * g)) / w.sum()


def peaks(F, energies, threshold=0.02):
    """Local maxima of |F| above the threshold: (energy, height)."""
    a = np.abs(F)
    idx = [i for i in range(1, len(a) - 1) if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > threshold]
    return [(energies[i], a[i]) for i in idx]


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=130)
    lip = LipkinModel(4, eps=2.0, V=-1 / 3, W=-1 / 4)
    Hp = lipkin_level_encoding(lip)
    H = Hp.matrix()
    n = Hp.n
    E, V = np.linalg.eigh(H)
    psi = np.zeros(2 ** n); psi[0] = 1.0                      # |0000>, every particle in the lower level
    p = np.abs(V.conj().T @ psi) ** 2
    levels = [(E[j], p[j]) for j in range(len(E)) if p[j] > 1e-10]
    count = 2   # ask for the two strongest local maxima in the stated window
    strong = sorted(levels, key=lambda q: -q[1])[:count]  # for comparison only
    print("=== Lipkin model on four qubits, reference |0000>: eigenvalues with weight in the reference")
    for e, w in levels:
        print(f"   E = {e:10.6f}   p = {w:.6f}")
    lam = sum(abs(c) for k, c in Hp.terms.items() if set(k) != {"I"})
    tau = 0.9 * np.pi / lam
    print(f"Pauli 1-norm of the traceless part Lambda = {lam:.6f}, sampling interval tau = 0.9 pi/Lambda = {tau:.6f}, "
          f"|E|_max tau = {np.abs(E).max() * tau:.4f} < pi")

    # ---------------------------------------------------------- Hadamard test
    U = propagator(H, tau)
    g1 = np.vdot(psi, U @ psi)
    pr, pi_ = hadamard_test(U, psi, "real"), hadamard_test(U, psi, "imag")
    print(f"\n=== Hadamard test at t = tau: g = {g1:.6f}; P(0) = {pr:.6f} and {pi_:.6f}, "
          f"2P(0) - 1 = {2 * pr - 1:.6f} and {2 * pi_ - 1:.6f}")
    assert abs(2 * pr - 1 - g1.real) < 1e-12 and abs(2 * pi_ - 1 - g1.imag) < 1e-12

    # ------------------------------------------------------------ the spectra
    K = 64
    grid = np.linspace(-6.0, 6.0, 24001)
    rng = np.random.default_rng(11)
    shots = 1000
    cases = {"exact": amplitudes(U, psi, K)}
    cases[f"{shots} shots"] = sampled(cases["exact"], shots, rng)
    # H as three internally commuting pieces: the Z, the XX and the YY strings
    pieces = []
    for letters in ("Z", "X", "Y"):
        part = PauliSum({k: c for k, c in Hp.terms.items() if set(k) - {"I"} == {letters}}, n)
        pieces.append(part.matrix())
    assert np.allclose(sum(pieces), H)
    heff = {}
    for r in (1, 2):
        pf = ProductFormula(pieces, 2)
        step = np.linalg.matrix_power(pf.step(tau / r), r)
        cases[f"order 2, dt = tau/{r}"] = amplitudes(step, psi, K)
        heff[r] = np.linalg.eigvalsh(effective_hamiltonian(pf.step(tau / r), tau / r))
    print(f"\n=== Peaks of |F(E)| from K = {K} samples, total time (K-1) tau = {(K - 1) * tau:.3f}, "
          f"resolution 2 pi/(K tau) = {2 * np.pi / (K * tau):.4f} (Table 4.spectrum)")
    print(f"{'case':>22s} " + " ".join(f"{'E':>9s} {'height':>7s}" for _ in strong))
    print(f"{'eigenvalues, weights':>22s} " + " ".join(f"{e:9.4f} {w:7.4f}" for e, w in strong))
    found = {}
    for name, g in cases.items():
        F = fourier_sum(g, tau, grid)
        pk = peaks(F, grid)
        # Rank by measured height, independently of the exact eigenvalues.
        row = sorted(pk, key=lambda q: -q[1])[:count]
        if len(row) < count:
            raise RuntimeError("Fewer than two peaks exceed the threshold")
        found[name] = row
        print(f"{name:>22s} " + " ".join(f"{e:9.4f} {a:7.4f}" for e, a in row))
    # An isolated line has known unit weight. It still produces side lobes.
    single = np.ones(K, dtype=complex)
    isolated = sorted(peaks(fourier_sum(single, tau, grid), grid), key=lambda q: -q[1])
    assert abs(isolated[0][0]) < 1e-10 and np.isclose(isolated[0][1], 1.)
    print(f"Single-line test: secondary maximum at |E|={abs(isolated[1][0]):.4f}"
          f" with height {isolated[1][1]:.5f}")
    noise = np.abs(fourier_sum(cases[f"{shots} shots"] - cases["exact"], tau, grid)).max()
    print(f"largest |F| of the shot noise alone: {noise:.4f}; the third level, of weight {levels[2][1]:.4f}, is below it")
    print("shifts of the lowest peak under the product formula against the effective Hamiltonian:")
    for r in (1, 2):
        shift_peak = found[f"order 2, dt = tau/{r}"][0][0] - found["exact"][0][0]
        print(f"   dt = tau/{r} = {tau / r:.4f}: peak shift {shift_peak:+.4f}, E0(H_eff) - E0 = {heff[r][0] - E[0]:+.4f}")

    # --------------------------------------------------------------- figure
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = {"exact": "k-", f"{shots} shots": "C0--", "order 2, dt = tau/1": "C1-.", "order 2, dt = tau/2": "C2:"}
    labels = {"exact": "exact evolution", f"{shots} shots": f"{shots} shots per point",
              "order 2, dt = tau/1": r"order 2, $\Delta t=\tau$", "order 2, dt = tau/2": r"order 2, $\Delta t=\tau/2$"}
    for name, g in cases.items():
        ax.plot(grid, np.abs(fourier_sum(g, tau, grid)), styles[name], lw=1.2, label=labels[name])
    for e, w in levels:
        ax.plot([e, e], [0, w], color="0.6", lw=3, alpha=0.5, zorder=0)
    ax.set_xlabel("$E$"); ax.set_ylabel("$|F(E)|$"); ax.set_xlim(-6, 5); ax.legend(fontsize=8)
    ax.set_title(f"Lipkin model, $|0000\\rangle$, $K={K}$ samples", fontsize=10)
    fig.tight_layout()
    print("figure written to", savefig(fig, 4, "spectrum"))
