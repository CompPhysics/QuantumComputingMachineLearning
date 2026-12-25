"""Appendix A, Sec. A.6.6: the resource estimates of the QDK, taken apart by instruction sets.

The resource estimator qdk.qre matches what a program requires with what a
machine provides, both written as instruction set architectures (ISAs).  For
the two complete programs of Table A.qdkestimates (the pair ansatz or the
refinement from two to four levels, each followed by two rodeo cycles) this
program prints

1. the traces: every block of the pipeline gate by gate, a third count next
   to the rule 2(w - 1) of chapter 7 and to the compiled QIR
   (Table A.qdktrace);
2. the instructions a program requires as written, and after the two
   rewritings of a fault-tolerant execution (Pauli-based computation and
   lattice surgery): logical qubits, surgery steps, T states;
3. the instructions the two hardware models provide, and the logical
   instruction sets that a code and a factory build from them;
4. the complete Pareto fronts of the estimates, with the logical clock
   slowed down by up to a factor four, and the composition of every point
   (Tables A.qdkfront and A.qdkfronts, Fig. A.isafronts);
5. the same estimate with three sources of T states (Table A.qdkfactories);
6. the two measures of effort side by side: two-qubit gates, and T states,
   physical qubits and runtime (Table A.qdkmeasures); the two compilations
   of the coarse term of the refinement path in both measures.

Needs:  pip install qdk pandas.   About one minute.
"""
import sys, time
from collections import Counter
import numpy as np

from qdk_pairing_setup import (need_qdk, start, context, Reference, uccd_angles, complete_programs,
                               qir_calls, K, N, G, TIMES)

MACHINE_LABELS = ("gate-based, error 1e-4, 100 ns gates", "neutral atoms, low-move surface code")


def fmt_time(seconds):
    return f"{seconds:.2f} s" if seconds < 120 else f"{seconds / 60:.0f} min"


def machines():
    """The two hardware models with the code and the T factory of Table A.qdkestimates."""
    from qdk.qre.models import GateBased, NeutralAtom, SurfaceCode, SurfaceCodeLowMove, RoundBasedFactory
    return {MACHINE_LABELS[0]: (GateBased(error_rate=1e-4, gate_time=100, measurement_time=500),
                                SurfaceCode.q() * RoundBasedFactory.q()),
            MACHINE_LABELS[1]: (NeutralAtom(), SurfaceCodeLowMove.q() * RoundBasedFactory.q())}


def isa_trace(op, args=()):
    """The trace of a Q# program: the logical instructions it executes, gate by gate."""
    from qdk.qre.application import QSharpApplication
    return QSharpApplication(op, args=args, use_trace_backend=True).get_trace()


def isa_counts(trace):
    from qdk.qre import instruction_name
    return Counter({instruction_name(i): n for i, n in trace.gate_counts.items()})


def fault_tolerant(trace, ts_per_rotation=16):
    """The trace after Pauli-based computation and lattice surgery:
    (logical qubits, lattice-surgery steps, T states, rewritten trace)."""
    from qdk.qre import PSSPC, LatticeSurgery, instruction_name
    surgery = LatticeSurgery().transform(PSSPC(num_ts_per_rotation=ts_per_rotation).transform(trace))
    t_states = {instruction_name(i): n for i, n in surgery.resource_states.items()}["T"]
    return surgery.total_qubits, isa_counts(surgery)["LATTICE_SURGERY"], t_states, surgery


def describe(entry):
    """One point of a Pareto front: the resources and the logical instruction set behind them."""
    from qdk.qre.instruction_ids import T, LATTICE_SURGERY
    from qdk.qre.property_keys import (DISTANCE, CODE_CYCLE_TIME, NUM_TS_PER_ROTATION, LOGICAL_COMPUTE_QUBITS,
                                       PHYSICAL_COMPUTE_QUBITS, PHYSICAL_FACTORY_QUBITS)
    code_node, factory = entry.source[LATTICE_SURGERY].instruction, entry.factories[T]
    return {"qubits": entry.qubits, "seconds": entry.runtime / 1e9, "error": round(entry.error, 4),
            "logical qubits": entry.properties[LOGICAL_COMPUTE_QUBITS], "distance": code_node.get_property(DISTANCE),
            "code cycle (us)": code_node.get_property(CODE_CYCLE_TIME) / 1e3,
            "compute qubits": entry.properties[PHYSICAL_COMPUTE_QUBITS],
            "factory qubits": entry.properties[PHYSICAL_FACTORY_QUBITS], "factories": factory.copies,
            "T per rotation": entry.properties[NUM_TS_PER_ROTATION], "T states": factory.states,
            "T error": entry.source[T].instruction.error_rate()}


def pareto_front(op, args, arch, isa_query, slow_down=(1.0, 1.5, 2.0, 3.0, 4.0), max_error=0.01):
    """All estimates that no other estimate beats in both qubits and runtime, sorted by qubits,
    together with the statistics of the search."""
    from qdk.qre import estimate, PSSPC, LatticeSurgery
    from qdk.qre.application import QSharpApplication
    trace_query = PSSPC.q() * LatticeSurgery.q(slow_down_factor=list(slow_down))
    table = estimate(QSharpApplication(op, args=args), arch, isa_query, trace_query, max_error=max_error)
    return sorted(table, key=lambda entry: entry.qubits), table.stats


def fewest_qubits(op, args, arch, isa_query, max_error=0.01):
    """The estimate with the fewest physical qubits at full clock speed."""
    from qdk.qre import estimate
    from qdk.qre.application import QSharpApplication
    return min(estimate(QSharpApplication(op, args=args), arch, isa_query, max_error=max_error), key=lambda e: e.qubits)


if __name__ == "__main__":
    need_qdk()
    try:
        import pandas as pd
        from qdk import qsharp
        from qdk.qre.models import (SurfaceCode, SurfaceCodeLowMove, RoundBasedFactory, Litinski19Factory, GSJ24Factory)
        from qdk.qre.property_keys import PHYSICAL_FACTORY_QUBITS
    except ImportError as err:
        sys.exit(f"the resource estimator qdk.qre needs qdk >= 1.34 and pandas: {err}")
    from importlib.metadata import version
    print("qdk", version("qdk"))
    t_start = time.time()
    ref = Reference()
    THETA, _ = uccd_angles()
    code = start()
    programs = complete_programs(code, THETA, ref.E0)
    ansatz_label, refine_label = programs

    # ================================================================ 1. traces
    print("\n=== 1. Traces of qdk.qre, gate by gate (Table A.qdktrace)")
    base = context("Base")
    blocks = [("pair ansatz, four parameters", "SampleAnsatz", (THETA,), 192),
              ("first-order step", "CountFirstOrderStep", (), 296),
              ("controlled first-order step", "CountControlledStep", (), 416),
              ("coarse term, Gray code", "CountCoarseGray", (), 14),
              ("refinement T = 30, 80 steps", "CountRefine", (30.0, 80), 2 * 80 * (296 + 14))]
    rows = [(label, getattr(code, name), args, expected, name) for label, name, args, expected in blocks]
    rows += [(label, op, args, None, None) for label, (op, args) in programs.items()]
    TRACES = {}
    print(f"{'program':36s} {'qubits':>6} {'H':>6} {'S,S+':>6} {'CNOT':>6} {'RZZ':>5} {'RZ':>5} {'X':>3} {'meas':>5} "
          f"{'gates':>7} {'depth':>6} {'CNOT-eq.':>9} {'chapter 7':>10}")
    for label, op, args, expected, name in rows:
        trace = TRACES[label] = isa_trace(op, args)
        c = isa_counts(trace)
        cnot_eq = c["CNOT"] + 2 * c["RZZ"]
        print(f"{label:36s} {trace.total_qubits:6d} {c['H']:6d} {c['S'] + c['S_DAG']:6d} {c['CNOT']:6d} {c['RZZ']:5d} "
              f"{c['RZ']:5d} {c['PAULI_X']:3d} {c['MEAS_RESET_Z']:5d} {trace.num_gates:7d} {trace.depth:6d} {cnot_eq:9d} "
              f"{expected if expected else '':>10}")
        assert sum(c.values()) == trace.num_gates
        assert c["RZ"] + c["RZZ"] == qsharp.logical_counts(op, *args)["rotationCount"]     # the estimator's rotations
        if expected:
            q = qir_calls(base.compile(getattr(base.code, name), *args))                    # the compiled QIR
            assert cnot_eq == expected == q["cx"] + q["cz"] + 2 * q["rzz"]
            assert (c["CNOT"], c["RZZ"], c["RZ"]) == (q["cx"], q["rzz"], q["rz"])
    print("three counts agree for every block: the rule of chapter 7, the calls of the base-profile QIR, and the trace")

    # ================================================ 2. the required instruction sets
    print("\n=== 2. What a program requires")
    trace = TRACES[ansatz_label]
    n_rot = isa_counts(trace)["RZ"] + isa_counts(trace)["RZZ"]
    print(f"instructions required by '{ansatz_label}' as written:")
    print(trace.required_isa.as_frame().sort_index().to_string())
    for label in programs:
        n_r = isa_counts(TRACES[label])["RZ"] + isa_counts(TRACES[label])["RZZ"]
        for n_t in (16, 20):
            qubits, steps, t_states, surgery = fault_tolerant(TRACES[label], n_t)
            print(f"{label:36s} {n_t} T states per rotation: {qubits} logical qubits, {steps} lattice-surgery steps, "
                  f"{t_states} T states = {n_r} x {n_t}")
            assert t_states == n_t * n_r and qubits == 28
    n_alg = trace.total_qubits
    assert 28 == 2 * n_alg + int(np.ceil(np.sqrt(8 * n_alg))) + 1                      # the layout of Beverland et al.
    print(f"logical qubits: 2n + ceil(sqrt(8n)) + 1 = 28 for the n = {n_alg} qubits of the algorithm")
    print("instructions required after the two rewritings:")
    print(surgery.required_isa.as_frame().to_string())

    # ================================================ 3. the provided instruction sets
    print("\n=== 3. What the machines provide")
    hardware = machines()
    gate_based, atoms = hardware[MACHINE_LABELS[0]][0], hardware[MACHINE_LABELS[1]][0]
    print("physical instructions of the neutral-atom model (space in qubits, time in ns):")
    print(atoms.provided_isa(atoms.context()).as_frame().sort_index().to_string())
    frame = gate_based.provided_isa(gate_based.context()).as_frame()
    print(f"physical instructions of the gate-based model: {len(frame)}, among them")
    print(frame.loc[["H", "CNOT", "T", "MEAS_Z"]].to_string())
    probe = machines()[MACHINE_LABELS[0]][0]            # a separate object: enumerating fills the caches of a model
    logical_isas = list((SurfaceCode.q() * RoundBasedFactory.q()).enumerate(probe.context()))
    by_space = sorted(logical_isas, key=lambda isa: isa.as_frame().loc["T", "space"])
    print(f"surface code x round-based factory on the gate-based model: {len(logical_isas)} logical instruction sets; "
          f"the smallest, median and largest factory:")
    for isa in (by_space[0], by_space[len(by_space) // 2], by_space[-1]):
        row = isa.as_frame().loc["T"]
        print(f"   one T state: {int(row['space']):7d} physical qubits, {row['time'] / 1e3:7.1f} us, error {row['error']:.1e}")

    # ================================================================ 4. the fronts
    print("\n=== 4. Pareto fronts: physical qubits against runtime, error budget 1 % (Tables A.qdkfront, A.qdkfronts)")
    fronts, summary = {}, {}
    for plabel, (op, args) in programs.items():
        for mlabel, (arch, isa_query) in hardware.items():
            front, stats = pareto_front(op, args, arch, isa_query)
            fronts[(plabel, mlabel)] = points = [describe(e) for e in front]
            fast = describe(fewest_qubits(op, args, arch, isa_query))                   # full clock speed
            summary[(plabel, mlabel)] = fast
            print(f"\n{plabel} | {mlabel}")
            print(f"{stats.num_isas} instruction sets x {stats.num_traces} traces, {stats.successful_estimates} within "
                  f"the error budget, {len(front)} on the front; fewest qubits at full speed: {fast['qubits']}, "
                  f"{fmt_time(fast['seconds'])}")
            table = pd.DataFrame(points)
            table["runtime"] = [fmt_time(s) for s in table.pop("seconds")]
            table["T error"] = [f"{x:.1e}" for x in table["T error"]]
            print(table.to_string(index=False))
            on_front = any(p["qubits"] == fast["qubits"] and abs(p["seconds"] - fast["seconds"]) < 1e-9 for p in points)
            print("the point of full clock speed is", "on the front" if on_front else "beaten in both by a point with a slower clock")
    # the anatomy of one front: pair ansatz on the gate-based model
    points = fronts[(ansatz_label, MACHINE_LABELS[0])]
    _, steps, _, _ = fault_tolerant(TRACES[ansatz_label], 16)
    print(f"\nanatomy of the front '{ansatz_label}' on the gate-based model")
    print(f"{'qubits':>7} {'=':>2} {'28 (2 d^2 - 1)':>15} {'+':>2} {'factories x size':>17}   {'runtime':>8}   {'steps x d x 1 us':>17} {'slow-down':>10}")
    for p in points:
        d = p["distance"]
        assert p["compute qubits"] == 28 * (2 * d * d - 1) and p["qubits"] == p["compute qubits"] + p["factory qubits"]
        per_factory = p["factory qubits"] // p["factories"]
        full_speed = steps * (p["T per rotation"] / 16) * d * 1e-6
        print(f"{p['qubits']:7d} {'=':>2} {p['compute qubits']:15d} {'+':>2} {p['factories']:8d} x {per_factory:5d}   "
              f"{p['seconds']:8.2f}   {steps * d * 1e-6:17.3f} {p['seconds'] / full_speed:10.2f}")
    share = lambda pts: (min(p["factory qubits"] / p["qubits"] for p in pts), max(p["factory qubits"] / p["qubits"] for p in pts))
    for plabel in programs:
        lo, hi = share(fronts[(plabel, MACHINE_LABELS[0])])
        print(f"share of the factories on the gate-based front, {plabel}: {100 * lo:.0f} to {100 * hi:.0f} per cent")
    print("\nthe four fronts, end to end:")
    for (plabel, mlabel), pts in fronts.items():
        first, last = pts[0], min(pts, key=lambda p: p["seconds"])
        print(f"   {plabel:36s} {mlabel.split(',')[0]:14s} {len(pts):2d} points; fewest qubits {first['qubits']:6d}, "
              f"{fmt_time(first['seconds']):>8}; fastest {last['qubits']:6d}, {fmt_time(last['seconds']):>8}")

    # ================================================================ 5. T-state models
    print(f"\n=== 5. Three sources of T states, '{ansatz_label}', fewest qubits at full speed (Table A.qdkfactories)")
    factory_models = {"round-based distillation": RoundBasedFactory, "Litinski distillation": Litinski19Factory,
                      "magic-state cultivation": GSJ24Factory}
    op, args = programs[ansatz_label]
    alternatives = {}
    print(f"{'hardware model':38s} {'T states from':26s} {'physical qubits':>15} {'in factories':>13} {'runtime':>10}")
    for mlabel, code_model in zip(MACHINE_LABELS, (SurfaceCode, SurfaceCodeLowMove)):
        arch = hardware[mlabel][0]
        for flabel, factory_model in factory_models.items():
            best = alternatives[(mlabel, flabel)] = fewest_qubits(op, args, arch, code_model.q() * factory_model.q())
            print(f"{mlabel:38s} {flabel:26s} {best.qubits:15d} {best.properties[PHYSICAL_FACTORY_QUBITS]:13d} "
                  f"{fmt_time(best.runtime / 1e9):>10}")
        assert alternatives[(mlabel, "round-based distillation")].qubits == summary[(ansatz_label, mlabel)]["qubits"]

    # ================================================================ 6. two measures
    print("\n=== 6. Two measures of effort (Table A.qdkmeasures; gate-based model, full clock speed)")
    cols = []
    for plabel in programs:
        c = isa_counts(TRACES[plabel])
        qubits, steps_p, t_states, _ = fault_tolerant(TRACES[plabel], 16)
        fast = summary[(plabel, MACHINE_LABELS[0])]
        clifford = c["H"] + c["S"] + c["S_DAG"] + c["CNOT"] + c["PAULI_X"]
        rotations = c["RZ"] + c["RZZ"]
        cols.append([c["CNOT"] + 2 * c["RZZ"], TRACES[plabel].num_gates, clifford, rotations,
                     (c["CNOT"] + 2 * c["RZZ"]) / rotations, qubits, t_states, fast["qubits"], fast["seconds"]])
    names = ["CNOT-equivalents", "all gates of the trace", "  Clifford gates (H, S, CNOT, X)", "  rotations (RZ, RZZ)",
             "CNOT-equivalents per rotation", "logical qubits", "T states, 16 per rotation", "physical qubits", "runtime (s)"]
    print(f"{'':34s} {'ansatz + filter':>16} {'refinement + filter':>20} {'ratio':>7}")
    for name, a, b in zip(names, *cols):
        fmt = (lambda x: f"{x:.2f}") if isinstance(a, float) else (lambda x: f"{x:d}")
        print(f"{name:34s} {fmt(a):>16} {fmt(b):>20} {b / a:7.1f}")

    print("\nthe coarse term of the refinement path in the two measures (16 T states per rotation, 4 per Toffoli gate):")
    for label, name in (("Gray-code phase polynomial", "CountCoarseGray"), ("library multi-controlled phase", "CountCoarseControlled")):
        tr = isa_trace(getattr(code, name))
        c = isa_counts(tr)
        qubits, steps_c, t_states, _ = fault_tolerant(tr, 16)
        print(f"   {label:31s} {c['CNOT']:2d} CNOT, {c['CCX']} Toffoli, {c['RZ']:2d} rotations, {tr.total_qubits} qubits  ->  "
              f"{t_states:3d} T states, {qubits} logical qubits, {steps_c:3d} surgery steps")
        assert t_states == 16 * c["RZ"] + 4 * c["CCX"]

    # ================================================================ figure
    from bookplot import savefig, plt
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
    styles = {MACHINE_LABELS[0]: "o-", MACHINE_LABELS[1]: "s-"}
    for i, ((plabel, mlabel), pts) in enumerate(fronts.items()):
        ax[0].plot([p["seconds"] for p in pts], [p["qubits"] for p in pts], styles[mlabel], color=f"C{i // 2}", ms=5, lw=1,
                   mfc="none" if "neutral" in mlabel else None,
                   label=f"{plabel.split(' + ')[0].split(' (')[0]}, {mlabel.split(',')[0]}")
    for (mlabel, flabel), e in alternatives.items():
        if flabel == "magic-state cultivation":
            ax[0].plot(e.runtime / 1e9, e.qubits, "*", color="C3", ms=11,
                       label="pair ansatz, cultivated T states" if "gate" in mlabel else None)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("runtime of one attempt (s)"); ax[0].set_ylabel("physical qubits")
    ax[0].set_title("Pareto fronts, two rodeo cycles, error budget 1 %", fontsize=10)
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which="both")
    # anatomy of the gate-based front of the ansatz program
    xs, ys = [p["seconds"] for p in points], [p["qubits"] for p in points]
    ax[1].step(xs[::-1] + [xs[0] * 1.6], ys[::-1] + [ys[0]], where="post", color="C0", lw=0.8, alpha=0.5)
    ax[1].fill_between(xs[::-1] + [xs[0] * 1.6], ys[::-1] + [ys[0]], 5e4, step="post", color="C0", alpha=0.08)
    for d, marker, face in ((9, "o", "C0"), (7, "s", "white")):
        sel = [p for p in points if p["distance"] == d]
        ax[1].plot([p["seconds"] for p in sel], [p["qubits"] for p in sel], marker, color="C0", mfc=face, ms=6,
                   label=f"code distance {d}")
    for p in points:
        ax[1].annotate(str(p["factories"]), (p["seconds"], p["qubits"]), textcoords="offset points",
                       xytext=(5, 4 if p["distance"] == 9 else -11), fontsize=8, color="C0")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(4.5e3, 4.5e4); ax[1].set_xlim(0.2, 2.2)
    ax[1].set_xticks([0.25, 0.5, 1, 2]); ax[1].set_xticklabels(["0.25", "0.5", "1", "2"]); ax[1].minorticks_off()
    ax[1].set_yticks([6000, 10000, 20000, 30000]); ax[1].set_yticklabels(["6000", "10000", "20000", "30000"])
    ax[1].text(0.9, 2.0e4, "possible, but another\npoint is better in both", fontsize=8, color="0.4", ha="center")
    ax[1].text(0.3, 5.3e3, "not possible within\nthe error budget", fontsize=8, color="0.4", ha="center")
    ax[1].set_xlabel("runtime of one attempt (s)"); ax[1].set_ylabel("physical qubits")
    ax[1].set_title("pair ansatz, gate-based model: number of T factories", fontsize=10)
    ax[1].legend(fontsize=8, loc="upper right"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    print("figure written to", savefig(fig, "appendixA", "isafronts"))
    print(f"({time.time() - t_start:.0f} s)")
