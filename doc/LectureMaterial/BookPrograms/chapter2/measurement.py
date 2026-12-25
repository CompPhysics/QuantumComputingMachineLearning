"""Chapter 2, Sec. 2.4: projective measurements.

Born-rule probabilities and post-measurement states for a single qubit
(Eqs. 2.bornrule-2.collapse), the trace form p = Tr(P rho) (Eq. 2.borntrace),
the marginal probability of one qubit in an n-qubit register
(Eq. 2.marginal), measurement in the X basis through a Hadamard
(Eq. 2.xbasis), and the statistics of repeated measurements: Fig. 2.shots
shows how the estimate of |alpha|^2 from N shots converges as 1/sqrt(N).
Runs in a few seconds.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np
import gates as G
from statevector import StateVector
from bookplot import savefig, plt


def measure_qubit(psi, qubit, rng=None, outcome=None):
    """Measure a qubit (0 is leftmost); return a new collapsed vector."""
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    dim = psi.size
    if dim < 2 or dim & (dim - 1):
        raise ValueError("The dimension must be a power of two")
    n = dim.bit_length() - 1
    if (not isinstance(qubit, (int, np.integer))
            or not 0 <= qubit < n):
        raise ValueError("Invalid qubit index")
    if not np.all(np.isfinite(psi)) or not np.isclose(
            np.vdot(psi, psi), 1, rtol=0, atol=1e-10):
        raise ValueError("Expected a normalized finite state")
    tensor = psi.reshape((2,) * n).copy()
    axes = tuple(a for a in range(n) if a != qubit)
    p = (abs(tensor) ** 2).sum(axis=axes)
    if outcome is None:
        rng = np.random.default_rng() if rng is None else rng
        outcome = int(rng.choice(2, p=p / p.sum()))
    if (not isinstance(outcome, (int, np.integer))
            or outcome not in (0, 1) or p[outcome] <= 0):
        raise ValueError("Invalid or impossible outcome")
    discard = [slice(None)] * n
    discard[qubit] = 1 - outcome
    tensor[tuple(discard)] = 0
    return outcome, float(p[outcome]), tensor.reshape(dim) / np.sqrt(p[outcome])

def projectors(n_qubits, qubit):
    """P_0 and P_1 for measuring `qubit` of an n-qubit register."""
    P = []
    for k in (0, 1):
        ops = [G.I] * n_qubits
        ops[qubit] = np.diag([1 - k, k]).astype(complex)
        P.append(G.kron(*ops))
    return P


def born_rule(psi, P):
    """p = <psi|P|psi> and the collapsed state P|psi>/sqrt(p)."""
    p = float(np.real(np.vdot(psi, P @ psi)))
    post = P @ psi / np.sqrt(p) if p > 0 else None
    return p, post


def zero_count_upper(shots, alpha=0.05):
    """One-sided binomial upper confidence limit after zero successes.

    The number of independent shots and the event are fixed in advance.
    """
    if (isinstance(shots, bool) or not isinstance(shots, (int, np.integer))
            or shots < 1 or not 0 < alpha < 1):
        raise ValueError("Use positive integer shots and 0 < alpha < 1")
    return -np.expm1(np.log(alpha) / shots)


def shots_experiment(psi, shots_list, rng):
    """Estimate P(0) from N single-shot measurements for each N in shots_list."""
    p0 = abs(psi[0]) ** 2
    est = []
    for N in shots_list:
        outcomes = rng.random(N) < (1 - p0)          # True means outcome 1
        est.append(1 - outcomes.mean())
    return np.array(est)


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    rng = np.random.default_rng(2026)
    # --- single qubit, Eqs. (2.bornrule)-(2.collapse)
    alpha, beta = np.sqrt(0.3), np.sqrt(0.7) * np.exp(0.4j)
    psi = np.array([alpha, beta])
    P0, P1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
    for k, P in enumerate((P0, P1)):
        p, post = born_rule(psi, P)
        print(f"outcome {k}: probability {p:.4f}, post-measurement state {post}")
    # --- the trace form, Eq. (2.borntrace)
    rho = np.outer(psi, psi.conj())
    assert abs(np.trace(P0 @ rho).real - 0.3) < 1e-12
    print("Tr(P_0 rho) =", np.trace(P0 @ rho).real)
    # --- expectation value of Z and of X
    print("<Z> = p0 - p1 =", np.vdot(psi, G.Z @ psi).real, "  <X> =", np.vdot(psi, G.X @ psi).real)
    # --- X-basis measurement through a Hadamard, Eq. (2.xbasis)
    plus = np.array([1, 1]) / np.sqrt(2)
    p_plus = abs(np.vdot(plus, psi)) ** 2
    p_h0 = abs((G.H @ psi)[0]) ** 2
    assert abs(p_plus - p_h0) < 1e-12
    print(f"P(+) = |<+|psi>|^2 = {p_plus:.4f} = P(0) after H = {p_h0:.4f}")
    # --- one qubit of a three-qubit register, Eq. (2.marginal)
    sv = StateVector(3).h(0).cnot(0, 1).ry(1.1, 2)
    P = projectors(3, 1)
    p_direct = [born_rule(sv.psi, Pk)[0] for Pk in P]
    assert np.allclose(p_direct, sv.marginal(1))
    print("P(qubit 1 = 0), P(qubit 1 = 1) in |Psi> =", sv.marginal(1))
    post = sv.copy(); out, p = post.measure(1, outcome=1)
    print("after finding qubit 1 = 1 the register is", post)
    outcome, probability, collapsed = measure_qubit(sv.psi, 1, outcome=1)
    assert outcome == 1 and np.isclose(probability, p_direct[1])
    assert np.allclose(collapsed, post.psi)
    try:
        measure_qubit([1, 0], 0, outcome=1)
    except ValueError:
        print("Impossible postselection correctly rejected")
    else:
        raise AssertionError("A zero-probability outcome must be rejected")

    # Degenerate observable diag(0,0,1): preserving vs resolving coherence.
    qutrit = np.ones(3, dtype=complex) / np.sqrt(3)
    p_zero, luders = born_rule(qutrit, np.diag([1, 1, 0]))
    rho_luders = np.outer(luders, luders.conj())
    rho_resolved = np.diag([0.5, 0.5, 0.0])
    assert np.isclose(p_zero, 2 / 3)
    assert np.isclose(rho_luders[0, 1], 0.5) and rho_resolved[0, 1] == 0
    print("Degenerate measurement: p(0) = 2/3; coherence after Luders = 1/2, after refinement = 0")

    # A Pauli-string measurement uses products of outcomes, not products of means.
    bell = np.array([1, 0, 0, 1]) / np.sqrt(2)
    XX = np.kron(G.X, G.X)
    transformed = np.kron(G.H, G.H) @ bell
    joint_probabilities = abs(transformed) ** 2
    xx_from_outcomes = np.dot([1, -1, -1, 1], joint_probabilities)
    xA = np.vdot(bell, np.kron(G.X, G.I) @ bell).real
    xB = np.vdot(bell, np.kron(G.I, G.X) @ bell).real
    assert np.isclose(xx_from_outcomes, np.vdot(bell, XX @ bell).real)
    assert np.isclose(xx_from_outcomes, 1) and np.isclose(xA * xB, 0)
    print("Bell pair: <XX> = 1, while <X_A><X_B> = 0")
    # For an eigenvalue +/-1 observable, Var(mean) = (1 - <P>**2)/N.
    mean_z = np.vdot(psi, G.Z @ psi).real
    assert np.isclose(1 - mean_z ** 2, 4 * 0.3 * 0.7)

    # Zero successes in a fixed number of independent shots.
    upper = zero_count_upper(100)
    assert np.isclose((1-upper)**100, .05)
    n = int(np.ceil(np.log(.05) / np.log1p(-.01)))
    assert .99**n <= .05 < .99**(n-1)
    print(f"Zero counts in 100 shots give a one-sided 95% upper limit of {upper:.6f}")
    print(f"At p=0.01 the probability of no hits in 100 shots is {.99**100:.6f}.")
    print(f"At least {n} shots give a 95% chance of one or more hits.")

    # --- Fig. 2.shots: statistics of repeated measurements
    shots = np.unique(np.logspace(0, 5, 40).astype(int))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for i in range(5):
        est = shots_experiment(psi, shots, rng)
        ax.plot(shots, est, "-", lw=0.9, alpha=0.8, label="independent runs" if i == 0 else None)
    ax.axhline(0.3, color="k", ls="--", lw=1, label=r"$|\alpha|^2 = 0.3$")
    err = np.sqrt(0.3 * 0.7 / shots)
    ax.fill_between(shots, 0.3 - err, 0.3 + err, color="gray", alpha=0.25, label=r"$\pm\sqrt{p(1-p)/N}$")
    ax.set_xscale("log"); ax.set_xlabel("number of shots $N$"); ax.set_ylabel("estimate of $P(0)$")
    ax.set_ylim(0, 0.8); ax.legend(loc="upper right")
    print("figure written to", savefig(fig, 2, "measurement_shots"))
