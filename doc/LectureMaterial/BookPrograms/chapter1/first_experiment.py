"""FYS5419, Chapter 1. One two-spin correlation, two questions.

Run from any working directory. Only NumPy, Matplotlib and the course
plotting helper are needed. A shot consumes a fresh copy of the state.
"""
from math import comb, sqrt
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from bookplot import plt, savefig

SEED = 5419
TRIALS = 10_000
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1.j], [1.j, 0.]])
Z = np.diag([1., -1.])
XX, YY, ZZ = [np.kron(op, op) for op in (X, Y, Z)]
H = (XX + YY + ZZ) / 4


def state(phi):
    """Computational order 00, 01, 10, 11. The phase is hidden from the classifier."""
    return np.array([0., 1., np.exp(1j*phi), 0.]) / sqrt(2)


def retained_weights(delta):
    """Best rank-one weights across the spin cut and the pair/label cut."""
    spins = state(0).reshape(2, 2)
    family = np.column_stack((state(0), state(delta))) / sqrt(2)
    return tuple(float(np.linalg.svd(a, compute_uv=False)[0]**2)
                 for a in (spins, family))


def expectation(psi, op):
    return np.vdot(psi, op @ psi).real


def majority_error(c, shots):
    """Exact sign error. Use odd shot counts to avoid a tie."""
    if not isinstance(shots, (int, np.integer)) or shots < 1 or shots % 2 == 0:
        raise ValueError("choose a positive odd integer")
    if not 0 < abs(c) <= 1:
        raise ValueError("a label requires 0 < |c| <= 1")
    p = (1 + abs(c)) / 2
    return sum(comb(shots, k)*p**k*(1-p)**(shots-k) for k in range(shots//2+1))


def experiment(c, shots, rng, trials=TRIALS):
    """Estimate energy and a sign label from the same X-basis records."""
    theoretical = majority_error(c, shots)
    psi = state(np.arccos(c))
    xx = expectation(psi, XX)
    energy = expectation(psi, H)
    assert np.isclose(xx, c) and np.isclose(expectation(psi, YY), c)
    assert np.isclose(expectation(psi, ZZ), -1.) and np.isclose(energy, c/2-.25)
    # Equal X outcomes have product +1. The classifier receives only these counts.
    k = rng.binomial(shots, (1+xx)/2, size=trials)
    estimate = 2*k/shots-1
    return dict(error=theoretical, observed=np.mean(np.sign(estimate) != np.sign(c)),
                energy=energy, expected_sd=sqrt((1-c*c)/(4*shots)),
                observed_sd=(estimate/2-.25).std(ddof=1))


def dimensions():
    return {"40 modes": comb(40, 20), "80 modes": comb(80, 40),
            "6 x 6 Hubbard": comb(36, 18)**2, "Two species": comb(40, 8)**2}


def main():
    for label, size in dimensions().items():
        print(f"{label:15s} {size:25,d} states")
    assert np.allclose(abs(state(0.))**2, abs(state(np.pi))**2)
    print("phase difference    spin | spin    pair | label")
    for delta in (0., np.pi/2, np.pi):
        spin, family = retained_weights(delta)
        print(f"{delta:16.6f}    {spin:.6f}       {family:.6f}")
        np.testing.assert_allclose([spin, family], [.5, .5*(1 + abs(np.cos(delta/2)))])
    print(f"\nSeed {SEED}, {TRIALS:,} experiments per row")
    print("   c  shots    E        sd(E)  observed     P(wrong sign)  observed")
    rng = np.random.default_rng(SEED)
    for c in (.8, .2, -.2, -.8):
        for n in (1, 25, 101):
            r = experiment(c, n, rng)
            print(f"{c:5.1f} {n:5d}  {r['energy']:6.3f}   {r['expected_sd']:.5f}  "
                  f"{r['observed_sd']:.5f}       {r['error']:.7f}    {r['observed']:.5f}")
    n = np.arange(1, 102, 2)
    fig, axes = plt.subplots(1, 2, figsize=(8.05, 3.15))
    for c, color, line in ((.2, "#263e65", "-"), (.8, "#00766d", "--")):
        style = dict(color=color, ls=line, lw=2, label=fr"$|c|={c}$")
        axes[0].plot(n, np.sqrt((1-c*c)/(4*n)), **style)
        axes[1].plot(n, [majority_error(c, int(m)) for m in n], **style)
    for ax, ylabel in zip(axes, ("Energy standard deviation", "Wrong-sign probability")):
        ax.set(xlabel="Copies of the state", ylabel=ylabel, xlim=(1,101), ylim=(0,.51))
        ax.set_xticks([1,25,51,75,101])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=.6, alpha=.3)
        ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, 1, "first_experiment")


if __name__ == "__main__":
    main()
