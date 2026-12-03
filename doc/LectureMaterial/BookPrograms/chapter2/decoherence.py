"""Chapter 2, Sec. 2.5.3: decoherence seen through the density matrix.

Two elementary noise channels on one qubit, written as Kraus maps
rho -> sum_k E_k rho E_k^dagger (Eq. 2.kraus): phase-flip dephasing, which multiplies the
off-diagonal elements of rho by (1 - 2p) and leaves the populations
untouched (Eq. 2.dephasing), and amplitude damping, which drives the qubit
towards |0> (Eq. 2.damping).  Fig. 2.decoherence shows the Bloch vector of
|+> under repeated application of each channel and their purity and entropy. Amplitude damping need not decrease purity
monotonically; its asymptotic ground state is pure.  Runs in a second.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from density_matrix import DensityMatrix
from bookplot import savefig, plt


def kraus_apply(rho, kraus):
    """rho -> sum_k E_k rho E_k^dagger."""
    return sum(E @ rho @ E.conj().T for E in kraus)


def _probability(value, name):
    if (not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"{name} must lie in [0, 1]")
    return float(np.real(value))


def dephasing(p):
    """With probability p a Z error hits the qubit."""
    p = _probability(p, "p")
    return [np.sqrt(1 - p) * G.I, np.sqrt(p) * G.Z]


def amplitude_damping(gamma):
    """|1> decays to |0> with probability gamma (spontaneous emission)."""
    gamma = _probability(gamma, "gamma")
    E0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    E1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    return [E0, E1]


def relaxation_parameters(t, T1, Tphi=np.inf):
    """Independent Markovian damping/dephasing: 1/T2 = 1/(2*T1) + 1/Tphi.

    Returns amplitude-damping gamma and phase-flip probability p. This is
    a specific relaxation model, not a universal identity for arbitrary noise.
    """
    if not np.isfinite(t) or t < 0 or np.isnan(T1) or np.isnan(Tphi) or T1 <= 0 or Tphi <= 0:
        raise ValueError("Expected finite t >= 0 and positive relaxation times")
    return -np.expm1(-t / T1), -np.expm1(-t / Tphi) / 2


def trajectory(rho0, kraus, steps):
    rho = rho0.copy()
    out = [DensityMatrix(rho)]
    for _ in range(steps):
        rho = kraus_apply(rho, kraus)
        out.append(DensityMatrix(rho))
    return out


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    plus = np.array([1, 1]) / np.sqrt(2)
    rho0 = np.outer(plus, plus.conj())
    # Kraus operators satisfy sum_k E_k^dagger E_k = I
    for kraus in (dephasing(0.1), amplitude_damping(0.1)):
        assert np.allclose(sum(E.conj().T @ E for E in kraus), G.I)
    # one dephasing step: off-diagonals scaled by 1 - 2p, Eq. (2.dephasing)
    p = 0.1
    rho1 = kraus_apply(rho0, dephasing(p))
    assert np.allclose(rho1, [[0.5, 0.5 * (1 - 2 * p)], [0.5 * (1 - 2 * p), 0.5]])
    print("rho(|+>) after one dephasing step with p = 0.1:\n", rho1.real)
    # p is a phase-flip probability, not a monotone decoherence strength.
    assert np.allclose(kraus_apply(rho0, dephasing(0)), rho0)
    assert np.allclose(kraus_apply(rho0, dephasing(0.5)), np.eye(2) / 2)
    assert np.allclose(kraus_apply(rho0, dephasing(1)), G.Z @ rho0 @ G.Z)
    print("Phase-flip endpoints: p=0 identity, p=1/2 full dephasing, p=1 unitary Z")
    # The analytic amplitude-damping map agrees for a complex input state.
    v = np.array([np.sqrt(0.3), 1j * np.sqrt(0.7)])
    rho = np.outer(v, v.conj())
    gamma = 0.3
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1 - gamma) * rho[0, 1]],
                         [np.sqrt(1 - gamma) * rho[1, 0], (1 - gamma) * rho[1, 1]]])
    result = kraus_apply(rho, amplitude_damping(gamma))
    assert np.allclose(result, expected)
    x, y, z = DensityMatrix(rho).bloch_vector()
    assert np.allclose(DensityMatrix(result).bloch_vector(),
                       [np.sqrt(1 - gamma) * x, np.sqrt(1 - gamma) * y, (1 - gamma) * z + gamma])
    # Ground state stays pure; a maximally mixed input becomes more pure.
    ground = np.diag([1.0, 0.0])
    assert np.allclose(kraus_apply(ground, amplitude_damping(gamma)), ground)
    mixed_out = DensityMatrix(kraus_apply(np.eye(2) / 2, amplitude_damping(gamma)))
    assert np.isclose(mixed_out.purity(), (1 + gamma ** 2) / 2)
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        actual = DensityMatrix(kraus_apply(rho0, amplitude_damping(g))).purity()
        assert np.isclose(actual, 1 - g * (1 - g) / 2)
    print("Amplitude damping: purity depends on the initial state and can increase")
    t, T1, Tphi = 0.7, 2.0, 3.0
    gamma_t, p_t = relaxation_parameters(t, T1, Tphi)
    relaxed = kraus_apply(kraus_apply(rho, amplitude_damping(gamma_t)), dephasing(p_t))
    assert np.allclose(relaxed[0, 1], rho[0, 1] * np.exp(-t * (1 / (2 * T1) + 1 / Tphi)))
    print("Independent Markovian relaxation model: 1/T2 = 1/(2*T1) + 1/Tphi verified")
    steps = 30
    deph = trajectory(rho0, dephasing(0.05), steps)
    damp = trajectory(rho0, amplitude_damping(0.08), steps)
    print(f"{'step':>4s} {'purity (dephasing)':>20s} {'purity (damping)':>18s} {'<Z> (damping)':>14s}")
    for k in (0, 5, 10, 20, 30):
        print(f"{k:4d} {deph[k].purity():20.4f} {damp[k].purity():18.4f} {damp[k].bloch_vector()[2]:14.4f}")
    # the fully dephased state is the maximally mixed state, entropy 1 bit
    final = trajectory(rho0, dephasing(0.5), 1)[-1]
    assert np.allclose(final.rho, np.eye(2) / 2) and abs(final.von_neumann_entropy() - 1) < 1e-12

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    t = np.arange(steps + 1)
    for ax, traj, title in ((axes[0], deph, "dephasing, $p=0.05$ per step"),
                            (axes[1], damp, r"amplitude damping, $\gamma=0.08$ per step")):
        r = np.array([d.bloch_vector() for d in traj])
        ax.plot(t, r[:, 0], label=r"$\langle X\rangle$")
        ax.plot(t, r[:, 2], label=r"$\langle Z\rangle$")
        ax.plot(t, [d.purity() for d in traj], "k--", label=r"purity $\mathrm{Tr}\rho^2$")
        ax.plot(t, [d.von_neumann_entropy() for d in traj], "k:", label=r"entropy $S(\rho)$")
        ax.set_xlabel("channel applications"); ax.set_title(title, fontsize=9)
    axes[0].set_ylim(-0.05, 1.05); axes[1].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=8, loc="center right")
    print("figure written to", savefig(fig, 2, "decoherence"))
