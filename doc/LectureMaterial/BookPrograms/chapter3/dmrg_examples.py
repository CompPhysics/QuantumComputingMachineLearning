"""Reproduce the tables and figures of Section 3.9.

Run python3 dmrg_examples.py in this folder. In a notebook call
main(output=Path("results")) to export three CSV files as well.
The small-system diagnostics use full vectors. The sweeps in dmrg.py do not.
"""
from pathlib import Path
import csv
import numpy as np

from dmrg import solve, expectation
from dmrg_models import make_model, exact, matrix
from mps_tools import from_vector, to_vector, schmidt_weights, sequential
from bookplot import plt, savefig

CAPS = {"lipkin": (1, 2, 3), "pairing": (1, 2, 3, 4),
        "heisenberg": (1, 2, 3, 4), "hubbard": (1, 2, 4, 8, 12, 16)}
INK, TEAL, RUST = "#163959", "#00796f", "#b34d25"


def spin_partition(psi, L):
    """Hubbard: change adjacent modes to all up then all down, including signs."""
    psi = np.asarray(psi)
    if psi.shape != (4**L,):
        raise ValueError("Expected 4**L site-ordered amplitudes")
    out = np.zeros_like(psi)
    for n in np.flatnonzero(psi):
        up = [(n >> (2*(L-1-i)+1)) & 1 for i in range(L)]
        down = [(n >> (2*(L-1-i))) & 1 for i in range(L)]
        exchanges = sum(up[i]*sum(down[:i]) for i in range(L))
        new = sum(b << (2*L-1-i) for i, b in enumerate(up + down))
        out[new] = (-1)**exchanges * psi[n]
    return out


def sector_loss(model, psi):
    """Check the conserved prefix charges on the full small-system vector."""
    q = np.zeros((1, len(model.target)), dtype=int)
    for _ in range(model.L):
        q = (q[:, None] + model.charges[None, :]).reshape(-1, len(model.target))
    cyclic = model.mod > 0
    q[:, cyclic] %= model.mod[cyclic]
    return float(np.linalg.norm(psi[(q != model.target).any(axis=1)])**2)


def observable(model, psi):
    """Independent local or collective checks for the four-unit experiments."""
    x = np.asarray(psi)
    L = model.L
    digits = (np.arange(x.size)[:, None] // model.d**np.arange(L-1, -1, -1)) % model.d
    if model.name == "lipkin":
        # Magnetization per pseudospin, 2<Jz>/L.
        return float(abs(x)**2 @ (2*digits.mean(axis=1) - 1))
    if model.name == "pairing":
        # Mean ordered off-diagonal pair transfer <Pp^dag Pq> for p != q.
        transfer = 0.
        for p in range(L):
            for q in range(L):
                i = np.flatnonzero((digits[:, p] == 0) & (digits[:, q] == 1))
                j = i + 2**(L-1-p) - 2**(L-1-q)
                transfer += np.vdot(x[j], x[i]).real
        return float(transfer / (L*(L-1)))
    if model.name == "heisenberg":
        # S_0.S_1 = swap_01/2 - I/4.
        swapped = x.reshape(2, 2, -1).swapaxes(0, 1).reshape(-1)
        return float(np.vdot(x, swapped).real/2 - .25)
    return float(abs(x)**2 @ (digits == 3).mean(axis=1))  # double occupancy per site


def compare(name):
    """Score each independently initialized DMRG run and its preparation circuit."""
    model = make_model(name)
    runs = [solve(model, chi) for chi in CAPS[name]]
    e0, psi = exact(model)
    H = matrix(model.mpo)
    assert np.linalg.norm(H @ psi - e0*psi) < 1e-10
    lam = schmidt_weights(psi, model.d, 2)
    rows = []
    for chi, result in zip(CAPS[name], runs):
        x = to_vector(result.cores)
        out, leak = sequential(result.cores)
        error = np.linalg.norm(x - out)
        F = abs(np.vdot(psi, x))**2
        residual = np.linalg.norm(H @ x - result.energy*x)
        assert abs(np.vdot(x, H @ x) - result.energy) < 1.e-10
        assert F <= 1 - lam[chi:].sum() + 1.e-10
        assert error < 1.e-10 and leak < 1.e-20 and sector_loss(model, x) < 1.e-20
        assert result.energy >= e0 - 1.e-10
        rows.append(dict(model=name, chi=chi, rank=int((lam > 1.e-13).sum()),
                         tail2=lam[2:].sum(), tail4=lam[4:].sum(), E0=e0,
                         E=result.energy, error=result.energy-e0, fidelity=F,
                         variance=residual**2, observable=observable(model, x),
                         exact_observable=observable(model, psi), sweeps=len(result.energies),
                         converged=result.converged, last_max_loss=result.discarded[-1],
                         sector_loss=sector_loss(model, x), circuit_error=error,
                         ancilla_loss=leak))
    return rows


def chain_data():
    """Compare isolated cuts, one successive compression and variational searches."""
    chain = make_model("heisenberg", L=12, periodic=False)
    e0, psi = exact(chain)
    print(f"\nOpen 12-spin chain, E0 = {e0:.11f}")
    cuts, sweeps = [], []
    for chi in (4, 8, 16):
        losses = [schmidt_weights(psi, 2, i)[chi:].sum() for i in range(1, chain.L)]
        compressed, discarded = from_vector(psi, 2, chi)
        Fc = abs(np.vdot(psi, to_vector(compressed)))**2
        assert np.isclose(1-Fc, sum(discarded), atol=1.e-12, rtol=0)
        for i, loss in enumerate(losses, 1):
            cuts.append(dict(chi=chi, cut=i, exact_tail=loss, svd_loss=discarded[i-1]))
        run = solve(chain, chi)
        F = abs(np.vdot(psi, to_vector(run.cores)))**2
        assert run.energy >= e0-1.e-10 and F <= 1-max(losses)+1.e-11
        for k, (e, w) in enumerate(zip(run.energies, run.discarded), 1):
            sweeps.append(dict(chi=chi, sweep=k, E=e, error=e-e0, max_local_loss=w,
                               final_fidelity=F, svd_fidelity=Fc))
        print(f"chi={chi:2d}: cuts 5,6 = {losses[4]:.8g}, {losses[5]:.8g}, "
              f"1-F(SVD) = {1-Fc:.8g}, 1-F(DMRG) = {1-F:.8g}")
        print("  Energy errors by sweep:", " ".join(f"{e-e0:.7g}" for e in run.energies))
    return cuts, sweeps


def plot_chain(cuts, sweeps):
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.42), layout="constrained")
    for chi, color, marker in [(4, INK, "o"), (8, TEAL, "s"), (16, RUST, "^")]:
        # Exact zeros are absent from logarithmic axes.
        for a, rows, key, value in ((ax[0], cuts, "cut", "exact_tail"),
                                    (ax[1], sweeps, "sweep", "error")):
            curve = [r for r in rows if r["chi"] == chi and r[value] > 0]
            a.semilogy([r[key] for r in curve], [r[value] for r in curve],
                       marker=marker, color=color, label=rf"$\chi={chi}$", ms=5, lw=1.7)
    for a in ax:
        a.spines[["right", "top"]].set_visible(False)
        a.grid(axis="y", color="#dddddd", linewidth=.6)
    ax[0].set(title="One cut of the exact state", xlabel="Sites on the left",
              ylabel="Discarded weight", xticks=range(3, 10))
    ax[1].set(title="Two-site DMRG", xlabel="Completed sweeps",
              ylabel=r"$E-E_0$  ($J=1$)", xticks=range(1, 6))
    ax[1].legend(frameon=False, loc="lower left", bbox_to_anchor=(.03, .03))
    return fig


def plot_sweep():
    """Tensor legs and index labels match the update in dmrg.py."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8.3, 2.8))
    ax.set(xlim=(-.65, 7.65), ylim=(-1.38, 1.4))
    ax.axis("off")

    def box(x, y, w, color, label):
        patch = FancyBboxPatch((x-w/2, y-.23), w, .46, boxstyle="round,pad=0.02,rounding_size=.05",
                               edgecolor=color, facecolor=color)
        ax.add_patch(patch)
        ax.text(x, y, label, color="white", ha="center", va="center", fontsize=12)

    for j in range(8):
        color = INK if j < 3 else TEAL if j > 4 else RUST
        ax.plot([j, j], [.42, .99], color=color, lw=1.8, zorder=0)
        ax.text(j, 1.17, (r"$s$", r"$t$")[j-3] if j in (3, 4) else rf"$s_{j}$",
                ha="center", va="center", fontsize=12)
        if j != 7:
            ax.plot([j, j+1], [.42, .42], color=INK, lw=1.6, zorder=0)
        if j not in (3, 4):
            box(j, .42, .56, color, rf"$A_{j}$")
    box(3.5, .42, 1.44, RUST, r"$\Theta_{a s t b}$")
    ax.text(2.54, .58, r"$a$", ha="center", fontsize=11)
    ax.text(4.46, .58, r"$b$", ha="center", fontsize=11)
    for x, label, color in [(1, "Left-canonical", INK), (3.5, "Optimize sites 3, 4", RUST),
                            (6, "Right-canonical", TEAL)]:
        ax.text(x, -.1, label, color=color, ha="center", va="center", weight="bold")
    ax.annotate("", xy=(5.96, -.59), xytext=(1.06, -.59),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=INK, mutation_scale=13))
    ax.text(3.5, -.95, r"Split $(a,s)\,|\,(t,b)$, retain the new bond and move one site",
            ha="center", va="center", color=INK, fontsize=11)
    fig.tight_layout(pad=.1)
    return fig


def lipkin_block(coupling=1.2):
    """Compare three truncations for the eight-doublet state in Chapter 12.

    D denotes the number of states retained. The SVD on the middle cut
    uses the known exact vector, whereas the sweep only receives the MPO.
    """
    model = make_model("lipkin", L=8, eps=1, V=-coupling/7, W=0)
    energy, psi = exact(model)
    coeff = psi.reshape(16, 16)
    left, s, _ = np.linalg.svd(coeff, full_matrices=False)
    rows = []
    for D in (2, 4):
        basis = left[:, :D]
        # (P tensor I) psi, where P projects onto D block states.
        projected = basis @ (basis.conj().T @ coeff)
        success = np.linalg.norm(projected)**2
        projected = projected.ravel() / np.sqrt(success)
        fid = abs(np.vdot(psi, projected))**2
        tail = float(s[D:] @ s[D:])
        np.testing.assert_allclose([success, fid], 1 - tail, rtol=0, atol=1e-12)
        cores, _ = from_vector(psi, 2, D)
        result = solve(model, chi=D)
        rows.append(dict(D=D, tail=tail, success=success,
                         svd_loss=1 - abs(np.vdot(psi, to_vector(cores)))**2,
                         dmrg_loss=1 - abs(np.vdot(psi, to_vector(result.cores)))**2,
                         energy_error=result.energy-energy))
    return rows


def main(output=None):
    rows = []
    print("Model        chi       energy      E - E0        F        variance   observable")
    for name in CAPS:
        results = compare(name)
        rows.extend(results)
        first = results[0]
        print(f"{name:12s} E0={first['E0']:.10f}, rank={first['rank']}, "
              f"tail(2)={first['tail2']:.9f}, tail(4)={first['tail4']:.9f}")
        for r in results:
            print(f"{name:12s} {r['chi']:3d} {r['E']:13.8f} {r['error']:11.4g} "
                  f"{r['fidelity']:.8f}  {r['variance']:10.4g}  {r['observable']:10.6f}")
    pairing = make_model("pairing")
    E, psi = exact(pairing)
    mps, losses = from_vector(psi, 2, 2)
    print(f"\nPairing, one SVD pass: E={expectation(mps, pairing.mpo):.9f}, F={1-sum(losses):.9f}")
    _, psi = exact(make_model("hubbard"))
    other = schmidt_weights(spin_partition(psi, 4), 2, 4)
    print(f"Hubbard, up/down partition: rank={(other > 1.e-13).sum()}, tail(4)={other[4:].sum():.9f}")
    print("Largest preparation error in vector norm:", max(r['circuit_error'] for r in rows))
    print("Eight-doublet Lipkin state, coupling 1.2")
    print("D      one cut       SVD pass       DMRG loss       E - E0")
    for r in lipkin_block():
        print(f"{r['D']}   {r['tail']:12.6g} {r['svd_loss']:12.6g} "
              f"{r['dmrg_loss']:14.6g} {r['energy_error']:12.6g}")
    cuts, sweeps = chain_data()
    savefig(plot_chain(cuts, sweeps), 3, "dmrg_chain")
    savefig(plot_sweep(), 3, "dmrg_sweep")
    if output is not None:
        folder = Path(output)
        folder.mkdir(exist_ok=True, parents=True)
        for label, data in [("models", rows), ("cuts", cuts), ("sweeps", sweeps)]:
            with (folder / f"dmrg_{label}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(data)


if __name__ == "__main__":
    main()
