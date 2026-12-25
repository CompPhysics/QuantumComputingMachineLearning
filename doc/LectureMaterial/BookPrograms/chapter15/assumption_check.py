"""FYS5419 capstone. What if the source in Chapter 1 leaks out of its sector?

Compare two estimators at the same total number of copies. Draw from
the exact outcome laws, independently for the X and Z settings.
"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from bookplot import plt, savefig


def risks(c, leak, copies):
    """Population RMSE for the one-setting and two-setting estimates."""
    if not (-1 <= c <= 1 and 0 <= leak <= 1):
        raise ValueError("unphysical correlation or contamination probability")
    n = np.asarray(copies)
    if not np.issubdtype(n.dtype, np.integer) or np.any(n < 2):
        raise ValueError("need at least two copies")
    nx = n // 2
    x, z = (1-leak)*c, 2*leak-1
    restricted = np.sqrt((leak/2)**2 + (1-x*x)/(4*n))
    checked = np.sqrt((1-x*x)/(4*nx) + (1-z*z)/(16*(n-nx)))
    return restricted, checked


def simulate(c, leak, copies, trials, rng):
    """Each of the two strategies consumes 'copies' preparations per trial."""
    risks(c, leak, copies)
    nx, nz = copies//2, copies-copies//2
    x, z = (1-leak)*c, 2*leak-1
    true_energy = (2*x+z)/4

    def sample(mean, n):
        return 2*rng.binomial(n, (1+mean)/2, size=trials)/n-1

    a = sample(x, copies)/2-.25
    b = sample(x, nx)/2+sample(z, nz)/4
    return tuple(np.sqrt(np.mean((est-true_energy)**2)) for est in (a, b))


def main():
    c, leak = .2, .04
    # Verify the mixture and all three Pauli correlations from its density matrix.
    ket = np.array([0., 1., np.exp(1j*np.arccos(c)), 0.])/np.sqrt(2)
    rho = (1-leak)*np.outer(ket, ket.conj()) + leak*np.diag([1., 0., 0., 0.])
    matrices = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
    mu = np.array([np.trace(rho @ np.kron(a, a)).real for a in matrices])
    assert np.allclose(mu, [(1-leak)*c, (1-leak)*c, 2*leak-1])
    assert np.isclose(mu.sum()/4, -.134)
    assert np.isclose(mu[0]/2-.25-mu.sum()/4, -leak/2)
    assert np.isclose(risks(c, 0., 100)[1], np.sqrt(2)*risks(c, 0., 100)[0])
    print("XX, YY, ZZ", mu, "  energy", round(mu.sum()/4, 6))
    print("Copies    X only (theory, sampled)    X and Z (theory, sampled)")
    rng = np.random.default_rng(541914)
    for n in (100, 1000, 10_000, 100_000):
        a, b = risks(c, leak, n)
        sa, sb = simulate(c, leak, n, 20_000, rng)
        print(f"{n:6d}       {a:.6f}   {sa:.6f}           {b:.6f}   {sb:.6f}")
    nx = np.arange(2, 2002, 2)
    a, b = risks(c, leak, nx)
    print("First even budget favoring two settings", nx[np.flatnonzero(b < a)[0]])
    n = 2*np.unique(np.geomspace(10, 50000, 240).astype(int))
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.23), sharey=True)
    for ax, q in zip(axes, [0., leak]):
        a, b = risks(c, q, n)
        ax.loglog(n, a, color="#263e65", label="X only", lw=2)
        ax.loglog(n, b, "--", color="#00766d", label="X and Z", lw=2)
        if q:
            ax.axhline(q/2, color="#a64016", ls=":", lw=1.3, label="Absolute bias")
        ax.set_title(f"Contamination {q:.0%}", loc="left", fontsize=11)
        ax.set_xlabel("Total copies")
        ax.grid(axis="y", color=".9")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Root-mean-square energy error")
    fig.tight_layout()
    savefig(fig, 15, "assumption_check")


if __name__ == "__main__":
    main()
