"""FYS5419, Chapter 15. Does the encoder learn the error of its state source?

Fit the same Chapter 12 staircase once per source. Only the 26 training
couplings enter the fit. Exact physical states at all 81 couplings are
used for scoring. This dense eight-qubit comparison is a numerical control.
"""
from pathlib import Path
import sys
import numpy as np

programs = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(programs / folder) for folder in ("chapter3", "chapter12", "common")]
from dmrg import solve
from dmrg_models import make_model
from mps_tools import to_vector
from lipkin_family import LipkinFamily, spectrum, ensemble, tail
from staircase import staircase, encode


def dmrg_state(coupling, cap):
    """One normalized, even-parity Lipkin state in the physical spin basis."""
    model = make_model("lipkin", 8, eps=1., V=-coupling/7, W=0.)
    result = solve(model, cap)
    psi = np.real_if_close(to_vector(result.cores))
    if np.iscomplexobj(psi) or not np.isclose(np.linalg.norm(psi), 1):
        raise ValueError("Expected a real, normalized state for this Hamiltonian")
    return psi


def losses(gates, states):
    """Nonzero-trash probabilities for a matrix of physical state columns."""
    kept = np.sum(np.abs(encode(gates, states))**2, axis=0)
    if np.any(kept > 1 + 1.e-11):
        raise ValueError("Invalid projection probabilities")
    return np.maximum(0., 1 - kept)


def compare(cap=None, latent=2):
    """Fit on training states only. None uses exact training vectors."""
    if latent not in (2, 4):
        raise ValueError("Choose two or four latent directions")
    family = LipkinFamily()
    train = family.index("train")
    exact = family.physical() @ family.states.T
    samples = exact[:, train] if cap is None else np.column_stack(
        [dmrg_state(x, cap) for x in family.chi[train]])
    # The encoder always keeps at most eight intermediate directions and
    # a fixed number of final directions. Its rank is independent of the DMRG bond cap.
    gates, discarded = staircase(samples / np.sqrt(len(train)), 8, 8, latent)
    fit = losses(gates, samples).mean()
    score = losses(gates, exact)
    np.testing.assert_allclose(fit, discarded.sum(), atol=1.e-12)
    # A dense, uncentered SVD gives the optimum possible projection loss
    # on the exact training family, independent of the preparation method.
    lam, _ = spectrum(ensemble(family.states[train]))
    bound = tail(lam, latent)
    assert score[train].mean() >= bound - 1.e-12
    if cap is None:
        np.testing.assert_allclose(fit, bound, atol=1.e-12)
    return dict(coupling=family.chi, score=score, fit=fit, bound=bound,
                validation=score[family.index("validation")].mean(),
                train=score[train].mean(), gap=score[family.index("gap")].mean(),
                extra=score[family.index("extrapolation")].mean(), indices=train)


def plot(rows):
    from bookplot import plt, savefig
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.8, 3.35),
                                 gridspec_kw={"width_ratios": [1, 1.5]})
    caps = [2, 4, None]
    x = np.arange(len(caps))
    ax.bar(x-.18, [rows[d]["fit"] for d in caps], .36, color="#486583",
           label="Fitting inputs")
    ax.bar(x+.18, [rows[d]["train"] for d in caps], .36, color="#b6551c",
           label="Exact inputs")
    ax.axhline(rows[None]["bound"], color="black", ls=":", lw=1.25, label="Exact bound")
    ax.set_xticks(x, ["2", "4", "exact"])
    ax.set(yscale="log", ylim=(2.e-4, .09), xlabel="Source bond cap",
           ylabel="Mean rejection probability", title="Same 26 couplings",)
    ax.legend(fontsize=8, frameon=False)
    grid = rows[None]["coupling"]
    bx.axvspan(.96, 1.2, alpha=.09, color="#1b3852")
    bx.axvspan(1.8, 2.4, alpha=.09, color="#1b3852")
    for d, color, style, label in zip(caps, ["#b6551c", "#18705d", "#243d68"],
                                     ["-", "-", "--"], ["Cap 2", "Cap 4", "Exact"]):
        bx.semilogy(grid, rows[d]["score"], color=color, ls=style, lw=1.65, label=label)
    bx.plot(grid[rows[None]["indices"]], np.full(26, .024),
            marker="|", color="black", markersize=5, ls="none",
            transform=bx.get_xaxis_transform())
    bx.set(xlabel=r"Coupling $\chi$", xlim=(0, 2.4), ylabel="Rejection probability",
           title="Exact states at all 81 couplings")
    bx.legend(loc="upper left", fontsize=8, frameon=False, ncol=3, columnspacing=.75)
    for panel in (ax, bx):
        panel.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, 15, "dmrg_encoder")


def main():
    rows = {d: compare(d) for d in (2, 4, 8, None)}
    print("Source          fit   exact train           gap   extrapolation")
    for d, r in rows.items():
        print(f"{str(d or 'exact'):>6} {r['fit']:12.8f} {r['train']:13.8f}"
              f" {r['gap']:13.8f} {r['extra']:15.8f}")
    np.testing.assert_allclose(rows[8]["score"], rows[None]["score"], atol=1.e-10)
    assert rows[2]["fit"] < rows[None]["bound"] < rows[2]["train"]
    assert rows[2]["train"] > 10 * rows[4]["train"]
    assert compare(None, latent=4)["train"] < rows[None]["train"]
    plot(rows)


if __name__ == "__main__":
    main()
