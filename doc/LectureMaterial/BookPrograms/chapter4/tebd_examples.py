"""Section 4.12. Matched real-time tests of TEBD and quantum circuits.

Run python3 tebd_examples.py to reproduce the figures and tables, or
python3 -c "import tebd_examples as t; t.main('results')" to also write CSVs.
NumPy state vectors and exact diagonalization are confined to small tests.
The long open chain is evolved directly as an MPS.
"""
import csv
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent/"chapter3"),
                str(here.parent/"common")]
from tebd_models import make_model, schedule, step_circuit
from tebd import TEBD
from dmrg_examples import sector_loss
from mpo_pauli import mapped_pauli
from mps_tools import to_vector, schmidt_weights
from statevector import StateVector
from pauli_circuits import gate_counts
from bookplot import plt, savefig

CAPS = {"lipkin": 2, "pairing": 2, "heisenberg": 2, "hubbard": 8}
LABELS = {"lipkin": "Upper-level fraction", "pairing": "Promoted pair fraction",
          "heisenberg": "Staggered magnetization", "hubbard": "Double occupation per site"}
INK, TEAL, RUST = "#163959", "#00796f", "#b34d25"


def initial_vector(model):
    """Same product as the TEBD constructor, in the site's digit convention."""
    if model.d**model.L > 256:
        raise ValueError("Use at most eight qubits in the dense comparison")
    x = np.zeros(model.d**model.L, complex)
    x[np.ravel_multi_index(tuple(model.start), (model.d,)*model.L)] = 1.
    return x


def observable_diagonal(model):
    """Value of the measured quantity on each computational basis state."""
    if model.d**model.L > 256:
        raise ValueError("Diagonal observable lookup is for the small tests")
    L, d = model.L, model.d
    digits = np.indices((d,)*L).reshape(L, -1)
    if model.name == "lipkin":
        return digits.mean(axis=0)
    if model.name == "pairing":
        return digits[L//2:].mean(axis=0)
    if model.name == "heisenberg":
        return ((-1.)**np.arange(L) @ (1-2*digits))/(2*L)
    return (digits == 3).mean(axis=0)


def entropy(x, model):
    """Half-chain entropy of a dense reference in bits, cutting whole sites."""
    w = schmidt_weights(x, model.d, model.L//2)
    w = w[w > 0]
    return float(-w @ np.log2(w))


def distance_budget(losses):
    """Triangle bound on vector distance to the untruncated product formula.

    Use 2*w/(1+sqrt(1-w)) for 2-2*sqrt(1-w) to avoid cancellation.
    This is not an estimate of infidelity or of product-formula error.
    """
    w = np.asarray(losses, float)
    return float(np.sqrt(2*w/(1+np.sqrt(np.maximum(0., 1-w)))).sum())


def compare(model, steps=10, T=1., caps=None, order=2):
    """At each time, compare ED, a gate circuit and one or more MPS caps.

    Returns one row per cap and sample including time zero. None disables
    user truncation. Keep the scalar phase for all vector comparisons.
    """
    if (not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 1
            or not np.isfinite(T) or not np.isreal(T)):
        raise ValueError("Use a positive number of steps and a finite real time")
    caps = tuple(caps) if caps is not None else (CAPS[model.name], None)
    if not caps or len(set(caps)) != len(caps):
        raise ValueError("Use at least one cap, without duplicates")
    x0 = initial_vector(model)
    # A second implementation from Ch. 3, independent of the TEBD layers.
    H = mapped_pauli(model).matrix()
    E, Q = np.linalg.eigh(H)
    a = Q.conj().T @ x0
    Einit = np.vdot(x0, H @ x0).real
    O = observable_diagonal(model)
    dt = T/steps
    gates = schedule(model, dt, order)
    step, phase = step_circuit(model, dt, order)
    reg = StateVector(step.n, x0)
    runs = [(cap, TEBD(model, cap)) for cap in caps]
    cnots = gate_counts(step)[1]
    rows = []
    for k in range(steps+1):
        if k:
            step.run(reg)
            reg.psi *= phase
            for _, mps in runs:
                for i, j, U in gates:
                    mps.apply(i, j, U)
        ref = Q @ (np.exp(-1j*E*(k*dt))*a)
        cir = reg.psi
        split = np.linalg.norm(ref-cir)
        oc = float(O @ abs(cir)**2)
        er = float(O @ abs(ref)**2)
        sc, sr = entropy(cir, model), entropy(ref, model)
        charge = sector_loss(model, cir)
        assert charge < 1e-20
        for cap, mps in runs:
            x = to_vector(mps.cores)
            trunc = np.linalg.norm(cir-x)
            total = np.linalg.norm(ref-x)
            bound = distance_budget(mps.losses)
            leak = sector_loss(model, x)
            assert abs(np.linalg.norm(x)-1.) < 1.e-10 and leak < 1.e-20
            assert trunc <= bound+1.e-10 and total <= trunc+split+1.e-10
            if cap is None or cap >= model.d**(model.L//2):
                assert trunc < 1.e-10, (model.name, k, trunc)
            rows.append(dict(model=model.name, order=order, steps=steps, dt=dt,
                             k=k, time=k*dt, chi=cap if cap is not None else "full",
                             cnot=k*cnots, bond_max=max(t.shape[-1] for t in mps.cores),
                             peak=mps.peak, splitting=split, compression=trunc,
                             total=total, distance_bound=bound, sum_loss=sum(mps.losses),
                             max_loss=max(mps.losses, default=0.), fidelity=abs(np.vdot(ref, x))**2,
                             exact_O=er, circuit_O=oc, mps_O=float(O @ abs(x)**2),
                             exact_S=sr, circuit_S=sc, mps_S=mps.entropy(model.L//2),
                             energy_drift=float(np.vdot(x, H @ x).real-Einit),
                             circuit_drift=float(np.vdot(cir, H @ cir).real-Einit),
                             leakage=leak, circuit_leakage=charge))
    return rows


def pair_limit(steps, T=1.):
    """A single Heisenberg bond. Rank one repeatedly removes its exchanged term."""
    model = make_model("heisenberg", L=2, periodic=False)
    return compare(model, steps, T, caps=(1,))[-1]


def two_time_loss(tau=.4, prior=.5):
    """Optimal rank-one loss on spin 0 for two Heisenberg snapshots.

    Evolve |01> to times tau and pi-tau at J=1. Return the two block
    densities, their weighted average and the two ways of truncating.
    """
    if not 0 <= prior <= 1 or not 0 <= tau <= np.pi:
        raise ValueError("use 0 <= prior <= 1 and 0 <= tau <= pi")
    model = make_model("heisenberg", L=2, periodic=False)
    blocks = []
    for time in (tau, np.pi - tau):
        [(_, _, gate)] = schedule(model, time)
        M = (gate @ initial_vector(model)).reshape(2, 2)
        blocks.append(M @ M.conj().T)
    prob = np.array([prior, 1 - prior])
    mean = prob[0]*blocks[0] + prob[1]*blocks[1]
    separate = prob @ np.linalg.eigvalsh(blocks)[:, 0]
    shared = np.linalg.eigvalsh(mean)[0]
    return np.array(blocks), mean, float(separate), float(shared)


def chain_trace(L=40, chi=8, dt=0.1, steps=30):
    """Open Heisenberg chain. No full state vector, Pauli list or global matrix."""
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Need at least one step")
    model = make_model("heisenberg", L=L, periodic=False)
    mps = TEBD(model, chi)
    gates = schedule(model, dt, order=2)
    cut = L//2
    signed_sz = (-1)**cut*np.diag([0.5, -0.5])
    rows = []
    for k in range(steps+1):
        before = len(mps.losses)
        if k:
            for i, j, U in gates:
                mps.apply(i, j, U)
        S = mps.entropy(cut)
        mz = float(np.real(mps.local(cut, signed_sz)))
        assert S <= np.log2(chi)+1.e-10 and abs(mz) <= .5+1.e-10
        rows.append(dict(L=L, chi=chi, dt=dt, time=k*dt, entropy=S, signed_sz=mz,
                         rank=mps.cores[cut-1].shape[-1],
                         max_step_loss=max(mps.losses[before:], default=0.),
                         entries=sum(a.size for a in mps.cores)))
    return rows


def compare_traces(coarse, fine, tol=0.01):
    """Absolute changes at shared times for two chain_trace runs.

    Use equal time grids to vary the cap, or refine the step at fixed cap.
    The maximum is over coarse samples, including the two endpoints.
    """
    if len(coarse) < 2 or len(fine) < 2 or not np.isfinite(tol) or tol < 0:
        raise ValueError("need two nonempty runs and a finite nonnegative tolerance")
    stride, remainder = divmod(len(fine)-1, len(coarse)-1)
    if remainder or stride < 1 or coarse[0]["L"] != fine[0]["L"]:
        raise ValueError("use the same chain and an integer refinement of the time grid")
    if stride > 1 and coarse[0]["chi"] != fine[0]["chi"]:
        raise ValueError("keep chi fixed when refining the time step")
    aligned = fine[::stride]
    times = np.array([a["time"] for a in coarse])
    if not np.allclose(times, [b["time"] for b in aligned], atol=1e-13, rtol=1e-13):
        raise ValueError("physical times must agree")

    def differences(key):
        return np.array([abs(a[key] - b[key]) for a, b in zip(coarse, aligned)])

    spin = differences("signed_sz")
    crossings = np.flatnonzero(spin > tol)
    return dict(final_spin=float(spin[-1]), max_spin=float(spin.max()),
                max_entropy=float(differences("entropy").max()),
                first_above=float(times[crossings[0]]) if crossings.size else None)


def _format_axes(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", lw=.6, color="#dddddd")


def plot_models(trajectories):
    """A diagonal observable for each of the four product-state quenches."""
    fig, axes = plt.subplots(2, 2, figsize=(8.55, 5.85), sharex=True)
    for ax, name in zip(axes.flat, CAPS):
        data = [r for r in trajectories if r["model"] == name and r["chi"] == CAPS[name]]
        t = [r["time"] for r in data]
        ax.plot(t, [r["exact_O"] for r in data], color=INK, lw=2.1, label="Exact")
        ax.plot(t, [r["circuit_O"] for r in data], "o", mfc="white", mec=TEAL, mew=1.4,
                ms=4.8, markevery=2, label="Circuit")
        ax.plot(t, [r["mps_O"] for r in data], "--", color=RUST, lw=1.9,
                label="TEBD at indicated cap")
        ax.set_title(name.capitalize()+"   ·   "+LABELS[name] + rf"  ($\chi={CAPS[name]}$)", fontsize=10)
        _format_axes(ax)
        ax.margins(x=.025)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               ncol=3, frameon=False, fontsize=10)
    fig.subplots_adjust(top=.86, wspace=.25, hspace=.29)
    for ax in axes[1]:
        ax.set_xlabel("Time")
    return fig


def plot_chain(rows):
    fig, axes = plt.subplots(1, 2, figsize=(8.45, 3.44), layout="constrained")
    for cap, color, style in [(4, RUST, "--"), (8, TEAL, "-."), (16, INK, "-"), (32, "#85529a", "o")]:
        part = [r for r in rows if r["chi"] == cap and r["dt"] == 0.1]
        t = [r["time"] for r in part]
        for a, key in zip(axes, ["entropy", "signed_sz"]):
            a.plot(t, [r[key] for r in part], style, lw=1.7, color=color, mfc="white", ms=4, markevery=3,
                   label=rf"$\chi={cap}$")
    for a in axes:
        a.set_xlabel("Time")
        _format_axes(a)
    axes[0].set_ylabel("Central entropy (bits)")
    axes[1].set_ylabel(r"$\langle S^z_{20}\rangle$")
    axes[0].legend(loc="upper left", frameon=False)
    return fig


def correlated_quench(steps=10, T=1., chi=4, initial_g=0.3, final_g=1.):
    """Pairing quench. Share the actual DMRG state, including preparation error."""
    from dmrg import solve
    from mps_tools import sequential
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Need at least one step")
    before = make_model("pairing", g=initial_g)
    after = make_model("pairing", g=final_g)
    state = solve(before, chi)
    mps = TEBD.from_dmrg(after, chi, state)
    prepared, leak = sequential(state.cores)
    assert leak < 1.e-20 and np.linalg.norm(prepared-to_vector(state.cores)) < 1.e-11
    reg = StateVector(4, prepared)
    dt = T/steps
    gates = schedule(after, dt)
    circuit, phase = step_circuit(after, dt)
    E, Q = np.linalg.eigh(mapped_pauli(after).matrix())
    amplitudes = Q.conj().T @ prepared
    obs = observable_diagonal(after)
    rows = []
    for k in range(steps+1):
        if k:
            circuit.run(reg)
            reg.psi *= phase
            for gate in gates:
                mps.apply(*gate)
        ref = Q @ (np.exp(-1j*k*dt*E)*amplitudes)
        v = to_vector(mps.cores)
        rows.append(dict(chi=chi, initial_g=initial_g, final_g=final_g, time=k*dt,
                         exact_O=float(obs @ abs(ref)**2), circuit_O=float(obs @ abs(reg.psi)**2),
                         mps_O=float(obs @ abs(v)**2), splitting=np.linalg.norm(ref-reg.psi),
                         compression=np.linalg.norm(v-reg.psi), total=np.linalg.norm(ref-v)))
    return rows


def main(output=None):
    """Recreate the tables, two illustrations and optional machine-readable data."""
    times, refinement = [], []
    print("Strang at T=1. Errors are phase-sensitive vector distances.")
    print("model        r  chi  CNOTs   splitting  compression   total    uncapped gap")
    for name, chi in CAPS.items():
        m = make_model(name)
        times.extend(compare(m, 20, T=2.))
        for order in (1, 2):
            for n in (5, 10, 20):
                data = compare(m, n, order=order, caps=(None,) if order==1 else (chi, None))
                last = [r for r in data if r["k"] == n]
                refinement.extend(last)
                if order == 2:
                    a, b = last
                    print(f"{name:11} {n:3d} {chi:3d} {a['cnot']:6d} {a['splitting']:11.6g}"
                          f" {a['compression']:11.6g} {a['total']:11.6g} {b['compression']:.3g}")
    print("Maximum uncapped distance at all sampled times:",
          max(r["compression"] for r in times if r["chi"]=="full"))
    _, _, separate, shared = two_time_loss()
    print(f"Two times, adaptive loss {separate:.6f}, shared loss {shared:.6f}")
    two = [pair_limit(n) for n in (2, 4, 8, 16, 32, 64)]
    for row in two:
        assert abs(row["fidelity"]-np.cos(.5)**2) < 1.e-11
        assert abs(row["sum_loss"]-row["steps"]*np.sin(.5/row["steps"])**2) < 1.e-11
    quench = correlated_quench()
    print("Pairing after changing g from 0.3 to 1.0, occupation, exact, circuit, MPS:",
          *(f"{quench[-1][key]:.8f}" for key in ("exact_O", "circuit_O", "mps_O")))
    print("Open 40-spin chain at t=4, cap, dt, entropy, local Sz, MPS entries")
    chain = []
    for chi, dt in [(4, .1), (8, .1), (16, .1), (32, .1), (32, .05)]:
        chain.extend(chain_trace(chi=chi, dt=dt, steps=round(4/dt)))
        b = chain[-1]
        print(f"{chi:4d} {dt:6.2f} {b['entropy']:11.7f} {b['signed_sz']:12.7f} {b['entries']:8d}")
    savefig(plot_models(times), 4, "tebd_models")
    savefig(plot_chain(chain), 4, "tebd_chain")
    if output is not None:
        folder = Path(output)
        folder.mkdir(exist_ok=True, parents=True)
        for name, data in [("dynamics", times), ("refinement", refinement), ("single_bond", two),
                           ("pairing_quench", quench), ("chain", chain)]:
            with (folder/f"tebd_{name}.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator="\n")
                w.writeheader()
                w.writerows(data)


if __name__ == "__main__":
    main()
