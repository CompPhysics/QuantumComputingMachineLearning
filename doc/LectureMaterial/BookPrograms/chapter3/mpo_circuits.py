"""Section 3.10. Reproduce the four-model comparison and Hubbard circuits.

Run python3 mpo_circuits.py. To save CSV files as well, use
python3 -c "import mpo_circuits as m; m.main('results')".
Only small-system checks use dense vectors. Operator conversion works locally.
"""
import csv
from pathlib import Path
import sys
import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "common")]
from dmrg import solve
from dmrg_models import exact
from mps_tools import schmidt_weights, sequential, to_vector
from mpo_pauli import (make_model, mapped_pauli, max_difference, mpo_to_pauli,
                       operator_ranks, projected_jw)
from orbital_order import (gadget_step, grouped_hubbard, hubbard_leakage, reorder_pauli,
                           reorder_state, sorted_terms, spin_order, split_hubbard, step_cost)
from order_scan import OBJECTIVES, minimizing_orders, scan
from line_gadgets import line_step, zz_rotation
from pauli_circuits import gate_counts
from statevector import StateVector
from bookplot import plt, savefig

ORDERS = {"Site": tuple(range(8)), "Spin": spin_order(4),
          "Opposite": (0, 4, 2, 6, 1, 5, 3, 7)}
INK, TEAL, RUST = "#163959", "#00796f", "#b34d25"


def four_models():
    """Compare coefficients and the energy of one finite-cap MPS per model."""
    rows = []
    for name, chi in (("lipkin", 2), ("pairing", 2), ("heisenberg", 2), ("hubbard", 8)):
        m = make_model(name)
        H = mpo_to_pauli(m.mpo)
        err = max_difference(H, mapped_pauli(m))
        if name in ("lipkin", "pairing"):
            err = max(err, max_difference(H, projected_jw(m)))
        run = solve(m, chi)
        y, leak = sequential(run.cores)
        E = H.expectation(y)
        ranks = operator_ranks(H)
        assert err < 1.e-12 and abs(E - run.energy) < 1.e-11
        assert leak < 1.e-20 and np.linalg.norm(to_vector(run.cores)-y) < 1.e-11
        assert step_cost(H)[1] == 2*sum((w-1)*n for w,n in H.weights().items() if w)
        rows.append(dict(model=name, qubits=H.n, strings=H.n_strings(),
                         max_weight=H.max_weight(), max_operator_rank=max(ranks),
                         ranks=ranks, cnot=step_cost(H)[1], coefficient_error=err,
                         cap=chi, energy_mpo=run.energy, energy_pauli=E.real,
                         energy_difference=abs(E-run.energy)))
    return rows


def hubbard_orders(dt=0.1):
    """Conjugate ONE sequence and compare it on three different layouts."""
    model = make_model("hubbard")
    H = grouped_hubbard(mpo_to_pauli(model.mpo))
    E, x = exact(model)
    # Qubit 0 is leftmost. The MPS uses two such qubits per physical site.
    reference_step = gadget_step(H, x, dt)
    rows = []
    for name, order in ORDERS.items():
        y = reorder_state(x, order)
        G = reorder_pauli(H, order)
        wrong = reorder_state(x, order, fermionic=False)
        if name == "Spin":
            assert max_difference(G, mapped_pauli(model, "spin")) < 1.e-12
        assert abs(G.expectation(y) - E) < 1.e-11
        spectra = [schmidt_weights(y, 2, i) for i in range(1, G.n)]
        ranks = tuple(int(np.sum(w > 1.e-13)) for w in spectra)
        tail = max(w[4:].sum() for w in spectra)
        out = gadget_step(G, y, dt)
        match = np.linalg.norm(out - reorder_state(reference_step, order))
        assert match < 1.e-11 and hubbard_leakage(out, order) < 1.e-20
        # Since the input is an exact eigenstate, exact evolution is a phase.
        error = np.linalg.norm(out - np.exp(-1j*dt*E)*y)
        phase = np.exp(-1j*dt*G.terms.get("I"*G.n, 0))
        counts = {}
        for method in ("swap", "parity"):
            c = line_step(G, dt, method)
            assert all(len(g.qubits) == 1 or abs(g.qubits[0]-g.qubits[1]) == 1
                       for g in c.gates)
            assert np.linalg.norm(phase*c.run(StateVector(G.n, y)).psi-out) < 1.e-11
            counts[method] = gate_counts(c)[1]
        rows.append(dict(layout=name, order=order, state_ranks=ranks,
                         operator_ranks=operator_ranks(G), max_tail4=tail,
                         logical=step_cost(G)[1], **counts, correct_energy=G.expectation(y).real,
                         unsigned_energy=G.expectation(wrong).real,
                         unsigned_fidelity=abs(np.vdot(y, wrong))**2,
                         dt=dt, matched_difference=match, step_error=error))
    return rows


def sequence_test(dt):
    """Distinguish an encoding change from a changed product formula."""
    model = make_model("hubbard")
    H = grouped_hubbard(mpo_to_pauli(model.mpo))
    E, x = exact(model)
    order = spin_order(model.L)
    G = reorder_pauli(H, order)
    y = reorder_state(x, order)
    def mismatch(A, B):
        return np.linalg.norm(reorder_state(gadget_step(A, x, dt), order)
                              - gadget_step(B, y, dt))
    grouped = gadget_step(H, x, dt)
    split = gadget_step(split_hubbard(H), x, dt)
    return dict(dt=dt, matched=mismatch(H, G),
                sorted_independently=mismatch(sorted_terms(H), sorted_terms(G)),
                step_error=np.linalg.norm(grouped-np.exp(-1j*E*dt)*x),
                leakage_grouped=hubbard_leakage(grouped, range(8)),
                leakage_split=hubbard_leakage(split, range(8)))


def plot_ranks(rows):
    """The same central cut in a wire diagram may partition different modes."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.35), layout="constrained")
    for a, key, title in zip(axes, ("state_ranks", "operator_ranks"),
                             ("Ground state", "Hamiltonian")):
        for r, color, marker, style in zip(rows, (INK, TEAL, RUST), ("o", "s", "^"),
                                            ("-", "-", "--")):
            a.plot(range(1, 8), r[key], color=color, marker=marker, lw=1.8, ms=6,
                   linestyle=style, mfc="white" if marker=="s" else color, label=r["layout"])
        a.set(title=title, xlabel="Qubits on the left", xticks=range(1, 8),
              ylabel="Schmidt rank", ylim=(0, 18 if key=="state_ranks" else 12))
        a.set_yticks(range(0, 19 if key=="state_ranks" else 13, 2))
        a.spines[["right", "top"]].set_visible(False)
        a.grid(axis="y", color="#dddddd", linewidth=.55)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, handlelength=1.7)
    return fig


def plot_ladder():
    """Draw the parity implementation from the verified elementary gate list."""
    from matplotlib.patches import FancyBboxPatch
    c = zz_rotation(5, 0, 4, 0.23)
    fig, ax = plt.subplots(figsize=(8.6, 3.05))
    ax.set(xlim=(-1.3, 14.9), ylim=(-.6, 5.55))
    ax.axis("off")
    for q in range(5):
        ax.plot([-.5, 14.6], [4-q]*2, color="#89939c", lw=.9)
        ax.text(-.78, 4-q, f"$q_{q}$", ha="right", va="center", fontsize=11)
    for start, end, color, title in [(0, 2, TEAL, "Right to left"),
                                     (3, 6, INK, "Collect parity"),
                                     (8, 14, INK, "Uncompute")]:
        ax.plot([start-.32, end+.32], [4.45]*2, lw=1.8, color=color)
        ax.text((start+end)/2, 4.77, title, ha="center", va="bottom",
                color=color, fontsize=9.5, weight="bold")
    for j, gate in enumerate(c.gates):
        if gate.name == "Rz":
            ax.add_patch(FancyBboxPatch((j-.71, -.29), 1.42, .58,
                         boxstyle="round,pad=0.03,rounding_size=.06", fc=RUST, ec=RUST, zorder=3))
            ax.text(j, 0, r"$R_z(2\theta)$", color="white", fontsize=9, zorder=4,
                    ha="center", va="center")
        else:
            a, b = (4-q for q in gate.qubits)
            color = TEAL if j<3 or j>11 else INK
            ax.plot([j,j],[a,b],lw=1.55,color=color)
            ax.plot(j,a,"o",color=color,ms=5.3)
            ax.plot(j,b,"o",mec=color,mfc="white",mew=1.45,ms=10)
            ax.plot(j,b,"+",color=color,ms=9.7,mew=1.35)
    return fig


def scan_summary(rows):
    """Count minimizers with a numerical tolerance for probability ties."""
    summary = []
    for key in OBJECTIVES:
        m = min(r[key] for r in rows)
        n = len(minimizing_orders(rows, key))
        summary.append(dict(metric=key, minimum=m, count=n))
    return summary


def main(output=None):
    models = four_models()
    print("model       qubits words weight max rank CNOT  chi    MPS energy   |dE|")
    for r in models:
        print(f"{r['model']:11} {r['qubits']:5} {r['strings']:5} {r['max_weight']:5}"
              f" {r['max_operator_rank']:6} {r['cnot']:6} {r['cap']:4}"
              f" {r['energy_mpo']:14.9f} {r['energy_difference']:.2g}")
    layout = hubbard_orders()
    for r in layout:
        print(f"{r['layout']:9} {r['order']}    CNOTs  {r['logical']:3}, {r['swap']:3}, {r['parity']:3}"
              f"    max tail(4) {r['max_tail4']:.8f}")
    spin = layout[1]
    print("Unsigned SWAP: E, fidelity", spin["unsigned_energy"], spin["unsigned_fidelity"])
    steps = [sequence_test(dt) for dt in (0.1, 0.05, 0.025)]
    print("dt       matched   independent   step error   grouped leak   split leak")
    for r in steps:
        print(" ".join(f"{v:12.5g}" for v in r.values()))
    all_orders = scan()
    by_order = {r["order"]: r for r in all_orders}
    assert len(by_order) == 40320
    for r in layout:
        a = by_order[r["order"]]
        assert all(a[k] == r[k] for k in ("logical","swap","parity"))
        assert a["state_rank"] == max(r["state_ranks"])
        assert a["operator_rank"] == max(r["operator_ranks"])
        assert abs(a["tail4"] - r["max_tail4"]) < 1.e-11
    summary = scan_summary(all_orders)
    print("All 8! encodings: metric, minimum, number of minimizers")
    for r in summary:
        print(f"{r['metric']:14} {r['minimum']:12.8g}  {r['count']:5}")
    savefig(plot_ranks(layout), 3, "mpo_ranks")
    savefig(plot_ladder(), 3, "zz_ladder")
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in [("four_models", models), ("hubbard_orders", layout),
                           ("sequences", steps), ("minima", summary), ("orders", all_orders)]:
            with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
                w.writeheader()
                w.writerows(data)


if __name__ == "__main__":
    main()
