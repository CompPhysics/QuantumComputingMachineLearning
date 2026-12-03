"""Appendix A, Sec. A.6.5: the pairing model through the tools of the QDK.

The Q# file pairing_model.qs holds the pieces of the eigenstate-preparation
pipeline of chapter 7 for four particles on four levels (eight qubits): the
Hamiltonian blocks, the pair ansatz, resolution refinement and the rodeo
cycle.  This program checks them against the programs of chapter 7 and then
uses what the QDK adds to a simulator:

1. every Q# block against ``PairingSplit`` of chapter7/trotter_pipeline.py
   (unitaries from ``dump_operation``; Table A.qdkvalidation);
2. resolution refinement 2 -> 4 levels and the rodeo filter, with deferred
   measurement and with mid-circuit measurement and shots, against
   ``pairing_refinement`` and ``RodeoFilter`` of chapter 7 (Fig. A.rodeoqdk);
3. gate counts from the compiled QIR (Table A.qdkgates);
4. logical counts and physical resource estimates (Table A.qdkestimates);
5. a run with depolarizing noise;
6. the model as one- and two-electron integrals in QDK/Chemistry (optional:
   pip install qdk-chemistry).

Needs:  pip install qdk pandas   (pandas for the resource estimator's tables).
About two minutes.
"""
import os, re, sys, time, pathlib
from collections import Counter
root = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())
os.environ.setdefault("QSHARP_PYTHON_TELEMETRY", "none")

import numpy as np
from tutorial_models import pairing_orbital

try:
    import qdk
    from qdk import qsharp
    HAVE_QDK = True
except ImportError:
    HAVE_QDK = False

HERE = pathlib.Path(__file__).resolve().parent
K, N, G = 4, 4, 1.0                      # levels, particles, pairing strength
SIGMA, DT, MU_BUF = 4.0, 0.25, 0.6       # rodeo width, maximal Trotter step, buffer of the path
# six cycle times |z|, z Gaussian of width sigma (the set of the QDK workshop notebook)
TIMES = [float(t) for t in np.abs(np.random.default_rng(7).normal(0.0, SIGMA, 6))]


def dumped(operation, *args):
    """Amplitudes written by the DumpMachine call of a Q# operation."""
    return np.array(qsharp.run(operation, 1, *args, save_events=True)[0]["dumps"][0].as_dense_state())


def unitary(body, n=8):
    """Matrix of a Q# statement acting on the register `qs` of n qubits."""
    return np.array(qsharp.dump_operation(f"qs => {body}", n))


def qir_gates(ctx, program, *args):
    qir = str(ctx.compile(getattr(ctx.code, program), *args))
    c = Counter(re.findall(r"call void @__quantum__qis__(\w+?)__(?:body|adj)", qir))
    c["cnot_eq"] = c["cx"] + c["cz"] + 2 * c["rzz"]
    return c


if __name__ == "__main__":
    if not HAVE_QDK:
        sys.exit("The QDK is not installed: pip install qdk pandas")
    from importlib.metadata import version
    from matrixfunctions import expm_hermitian
    from trotter_pipeline import PairingSplit, trotter_stepper
    from refinement import pairing_refinement
    from rodeo import RodeoFilter
    from own_pairing import vqe_pairing
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print("qdk", version("qdk"))
    source = (HERE / "pairing_model.qs").read_text()
    qsharp.init()
    qsharp.eval(source)

    # the reference of chapter 7: the N = 4 sector (70 determinants) of the eight-qubit register
    split = PairingSplit(K, N, G)
    SECTOR = np.array(split.basis.states)                 # basis-state indices, qubit 0 = most significant bit
    H = split.H
    evals, evecs = np.linalg.eigh(H)
    E0, GS = evals[0], evecs[:, 0]
    hf = np.zeros(len(SECTOR)); hf[split.basis.position[0b11110000]] = 1.0
    in_sector = lambda U: U[np.ix_(SECTOR, SECTOR)]
    print(f"sector dimension {len(SECTOR)}, E0 = {E0:.6f}, overlap of the Hartree-Fock determinant {abs(GS @ hf) ** 2:.4f}")
    assert abs(E0 - np.linalg.eigvalsh(pairing_orbital(K, G).matrix()[np.ix_(SECTOR, SECTOR)])[0]) < 1e-10

    # ======================================================== 1. the blocks
    print("\n=== 1. Q# blocks against chapter 7 (max |U_QDK - U_book| in the N = 4 sector)")
    tau = 0.37
    pairs = [(p, q) for p in range(K) for q in range(p + 1, K)]
    checks = [
        ("PairHop: exp(-i tau h_13)", in_sector(unitary(f"PairHop({tau}, {G}, 1, 3, qs)")), split.hop(pairs.index((1, 3)), tau)),
        ("Diagonal: exp(-i tau D)", in_sector(unitary(f"Diagonal({tau}, {G}, qs)")), np.diag(np.exp(-1j * tau * split.d))),
        ("FirstOrderStep, dt = 0.25", in_sector(unitary(f"FirstOrderStep(0.25, {G}, qs)")), split.step(0.25, 1)),
        ("TrotterStep, dt = 0.25", in_sector(unitary(f"TrotterStep(0.25, {G}, qs)")), split.step(0.25, 2)),
        ("Evolve, t = 1, four steps", in_sector(unitary(f"Evolve(1.0, 4, {G}, qs)")), np.linalg.matrix_power(split.step(0.25, 2), 4)),
    ]
    UC = unitary(f"Controlled Evolve([qs[0]], (0.5, 2, {G}, qs[1...]))", 9)          # control = qubit 0
    checks += [("Controlled Evolve, control = 1", UC[np.ix_(256 + SECTOR, 256 + SECTOR)], np.linalg.matrix_power(split.step(0.25, 2), 2)),
               ("Controlled Evolve, control = 0", UC[np.ix_(SECTOR, SECTOR)], np.eye(len(SECTOR)))]
    for label, U_qdk, U_book in checks:
        err = np.abs(U_qdk - U_book).max()
        print(f"{label:32s} {err:.1e}")
        assert err < 1e-5                       # dump_operation returns single-precision digits
    U4 = in_sector(unitary(f"Evolve(1.0, 4, {G}, qs)"))
    err_qdk = np.linalg.norm(U4 - expm_hermitian(H, -1j), 2)
    err_book = np.linalg.norm(np.linalg.matrix_power(split.step(0.25, 2), 4) - expm_hermitian(H, -1j), 2)
    print(f"product-formula error ||U - exp(-iH)||, four second-order steps: QDK {err_qdk:.3e}, chapter 7 {err_book:.3e}")
    A = unitary("CoarseTerm(0.37, 0.6, qs)", 4)
    B = unitary("PhaseOnAllZero(0.37 * 0.6, qs)", 4)
    print(f"coarse term, library gate against the Gray-code phase polynomial: {np.abs(A - A[0, 0] / B[0, 0] * B).max():.1e} "
          f"up to the global phase")

    # ======================================================== 2. the pair ansatz, refinement, rodeo
    print("\n=== 2. The pair ansatz, resolution refinement and the rodeo filter")
    E_vqe, theta, _, _ = vqe_pairing(4, 2, G, "orbital", "uccd")            # angles from the notes' VQE
    THETA = [float(t) for t in theta]
    psi = dumped(qdk.code.DumpPairLadder, THETA, [(0, 2), (0, 3), (1, 2), (1, 3)], 2, 4)[SECTOR]
    E_qdk = np.vdot(psi, H @ psi).real
    print(f"pair ansatz in Q#: energy {E_qdk:.6f} (notes {E_vqe:.6f}), infidelity {1 - abs(GS @ psi) ** 2:.2e}")
    assert abs(E_qdk - E_vqe) < 1e-9

    rr = pairing_refinement(2, 4, N, G, buffer=MU_BUF)
    print(f"{'T':>4} {'steps':>6} {'p (QDK)':>10} {'p (chapter 7)':>14} {'|<notes|QDK>|':>14}")
    for T, n_s in ((16, 43), (30, 80)):
        psi = dumped(qdk.code.DumpRefine, float(T), n_s, MU_BUF, G)[SECTOR]
        ref = rr.evolve(T, n_s, stepper=trotter_stepper(split, rr, 2))
        print(f"{T:4d} {n_s:6d} {abs(GS @ psi) ** 2:10.6f} {rr.overlap(ref):14.6f} {abs(np.vdot(ref, psi)):13.9f}")
        assert abs(abs(np.vdot(ref, psi)) - 1) < 1e-8
    refined = psi                                           # T = 30, 80 steps

    def qdk_rodeo(refine, times, E):
        """Accepted branch after the cycles `times` (deferred measurement): (state in the sector, acceptance)."""
        amp = dumped(qdk.code.DumpRodeo, refine, 30.0, 80, MU_BUF, [float(t) for t in times], float(E), DT, G)
        branch = amp.reshape(2 ** 8, 2 ** len(times))[SECTOR, 0]           # all ancillas in |0>
        P = float(np.vdot(branch, branch).real)
        return branch / np.sqrt(P), P

    book = RodeoFilter(H, sigma=SIGMA, evolution=split.evolution(DT))      # the same digital evolution
    print(f"\nrodeo cycles at E = E0 with the times {np.round(TIMES[:4], 3)}, sigma = {SIGMA}, dt = {DT}")
    print(f"{'input':>26} {'cycles':>6} {'1-F (QDK)':>10} {'1-F (notes)':>11} {'P (QDK)':>9} {'P (notes)':>9}")
    for label, refine, vec in (("Hartree-Fock determinant", False, hf.astype(complex)), ("refined, T = 30", True, refined)):
        phi, P_book = vec.copy(), 1.0
        for M in range(1, 5):
            phi, p = book.cycle(phi, TIMES[M - 1], E0)
            P_book *= p
            state_qdk, P_qdk = qdk_rodeo(refine, TIMES[:M], E0)
            f_qdk, f_book = 1 - abs(GS @ state_qdk) ** 2, 1 - abs(GS @ phi) ** 2
            print(f"{label:>26} {M:6d} {f_qdk:10.2e} {f_book:11.2e} {P_qdk:9.4f} {P_book:9.4f}")
            assert abs(P_qdk - P_book) < 1e-7 and abs(f_qdk - f_book) < 1e-7

    shots = 600
    t0 = time.time()
    runs = qsharp.run(qdk.code.HFAndFilter, shots, TIMES[:3], float(E0), DT, G, seed=1000)
    accepted = np.mean([all(r == qsharp.Result.Zero for r in shot) for shot in runs])
    _, P3 = qdk_rodeo(False, TIMES[:3], E0)
    print(f"mid-circuit measurement, {shots} shots of HFAndFilter with three cycles: acceptance {accepted:.3f} "
          f"+- {np.sqrt(P3 * (1 - P3) / shots):.3f}, exact {P3:.4f}  ({time.time() - t0:.0f} s)")
    assert abs(accepted - P3) < 4 * np.sqrt(P3 * (1 - P3) / shots)

    # energy scan: the filter as a spectrometer
    scan_times = TIMES[1:5]
    E_scan = np.linspace(-0.5, 4.5, 41)
    t0 = time.time()
    P_qdk = np.array([qdk_rodeo(False, scan_times, E)[1] for E in E_scan])
    E_fine = np.linspace(-0.5, 4.5, 401)
    P_book = np.array([book.all_zero_probability(hf.astype(complex), scan_times, E) for E in E_fine])
    assert np.abs(P_qdk - np.interp(E_scan, E_fine, P_book)).max() < 2e-3
    weights = np.abs(evecs.T @ hf) ** 2
    peaks = [(E_k, w_k) for E_k, w_k in zip(evals, weights) if w_k > 1e-3 and E_k < 4.5]
    print(f"energy scan from the Hartree-Fock determinant, {len(E_scan)} energies in {time.time() - t0:.0f} s: "
          f"maximum at E = {E_scan[P_qdk.argmax()]:.3f}")
    print("eigenvalues with weight in the determinant:", ", ".join(f"{e:.3f} ({w:.3f})" for e, w in peaks))

    from bookplot import savefig, plt
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    ax.plot(E_fine, P_book, "-", color="0.4", label="chapter 7 program")
    ax.plot(E_scan, P_qdk, "o", ms=4, color="C3", label="QDK simulator")
    for e, w in peaks:
        ax.axvline(e, ls=":", color="C0", lw=0.8)
    ax.set_xlabel("target energy $E$"); ax.set_ylabel("probability of four accepted cycles")
    ax.legend(frameon=False)
    savefig(fig, "appendixA", "rodeoqdk")

    # ======================================================== 3. gate counts from QIR
    print("\n=== 3. Native gates of the base-profile QIR (CNOT-equivalents = CNOT + 2 Rzz)")
    base = qdk.Context(target_profile=qsharp.TargetProfile.Base)
    base.eval(source)
    rows = [("pair ansatz, four parameters", qir_gates(base, "SampleAnsatz", THETA), 192),
            ("first-order step", qir_gates(base, "CountFirstOrderStep"), 296),
            ("controlled first-order step", qir_gates(base, "CountControlledStep"), 416),
            ("coarse term, Gray code", qir_gates(base, "CountCoarseGray"), 14),
            ("refinement T = 16, 43 steps", qir_gates(base, "CountRefine", 16.0, 43), 2 * 43 * 310),
            ("refinement T = 30, 80 steps", qir_gates(base, "CountRefine", 30.0, 80), 2 * 80 * 310)]
    print(f"{'program':30s} {'CNOT':>6} {'Rzz':>6} {'Rz':>6} {'CNOT-eq.':>9} {'expected':>9}")
    for label, c, expected in rows:
        print(f"{label:30s} {c['cx']:6d} {c['rzz']:6d} {c['rz']:6d} {c['cnot_eq']:9d} {expected:9d}")
        assert c["cnot_eq"] == expected
    c = qir_gates(base, "CountCoarseControlled")
    aux = qsharp.logical_counts(qdk.code.CountCoarseControlled)["numQubits"] - 4
    print(f"coarse term with the library's multi-controlled phase gate: {c['ccx']} Toffoli and {c['cx']} CNOT gates, "
          f"{aux} auxiliary qubits")

    # ======================================================== 4. resource estimates
    print("\n=== 4. Logical counts and physical resource estimates (two rodeo cycles each)")
    T2 = TIMES[1:3]
    programs = {"pair ansatz + filter": (qdk.code.AnsatzAndFilter, (THETA, T2, float(E0), DT, G)),
                "refinement (T = 30) + filter": (qdk.code.RefineAndFilter, (30.0, 80, MU_BUF, T2, float(E0), DT, G))}
    print(f"{'program':30s} {'qubits':>7} {'rotations':>10} {'rotation depth':>15} {'CCZ':>4} {'T':>3}")
    for label, (op, args) in programs.items():
        lc = qsharp.logical_counts(op, *args)
        print(f"{label:30s} {lc['numQubits']:7d} {lc['rotationCount']:10d} {lc['rotationDepth']:15d} {lc['cczCount']:4d} {lc['tCount']:3d}")
    try:
        from qdk.qre import estimate
        from qdk.qre.application import QSharpApplication
        from qdk.qre.models import GateBased, NeutralAtom, SurfaceCode, SurfaceCodeLowMove, RoundBasedFactory
        machines = {"gate-based, error 1e-4, 100 ns": (GateBased(error_rate=1e-4, gate_time=100, measurement_time=500),
                                                       SurfaceCode.q() * RoundBasedFactory.q()),
                    "neutral atoms, low-move code": (NeutralAtom(), SurfaceCodeLowMove.q() * RoundBasedFactory.q())}
        print(f"{'program':30s} {'hardware model':32s} {'physical qubits':>16} {'runtime':>10}")
        for plabel, (op, args) in programs.items():
            app = QSharpApplication(op, args=args)
            for mlabel, (arch, isa) in machines.items():
                table = estimate(app, arch, isa_query=isa, max_error=0.01).as_frame()
                best = table.sort_values("qubits").iloc[0]            # fewest qubits on the Pareto front
                seconds = best["runtime"].total_seconds()
                runtime = f"{seconds:.2f} s" if seconds < 120 else f"{seconds / 60:.0f} min"
                print(f"{plabel:30s} {mlabel:32s} {int(best['qubits']):16d} {runtime:>10}")
    except ImportError as err:
        print("resource estimator skipped:", err)

    # ======================================================== 5. noise
    print("\n=== 5. Pair ansatz + two rodeo cycles with depolarizing noise (100 shots per level)")
    paired = lambda bits: sum(bits) == N and all(bits[2 * p] == bits[2 * p + 1] for p in range(K))
    t0 = time.time()
    print(f"{'noise p':>8} {'acceptance':>11} {'accepted runs in the paired N = 4 sector':>41}")
    for p in (0.0, 1e-5, 1e-4, 1e-3):
        kwargs = {} if p == 0 else {"noise": qsharp.DepolarizingNoise(p)}
        runs = qsharp.run(qdk.code.AnsatzAndFilter, 100, THETA, T2, float(E0), DT, G, seed=5, **kwargs)
        ok = [all(r == qsharp.Result.Zero for r in anc) for anc, _ in runs]
        good = [paired([r == qsharp.Result.One for r in reg]) for (_, reg), a in zip(runs, ok) if a]
        print(f"{p:8.0e} {np.mean(ok):11.2f} {np.mean(good) if good else float('nan'):41.2f}")
    print(f"({time.time() - t0:.0f} s)")

    # ======================================================== 6. QDK/Chemistry
    print("\n=== 6. The pairing model in QDK/Chemistry")
    try:
        import qdk_chemistry.data as qcd
        from qdk_chemistry.algorithms import create
        from qdk_chemistry.utils import Logger
        Logger.set_global_level("warn")
    except ImportError:
        sys.exit("qdk-chemistry is not installed; skipped")
    print("qdk-chemistry", version("qdk-chemistry"))

    def pairing_integrals(k, g):
        """One- and two-electron integrals in chemists' notation: h_pp = p,
        (pq|pq) = (pq|qp) = -g/2 (pair transfer and its exchange partner),
        (pp|qq) = -g/4 (removes the density part of the partner), (pp|pp) = -g/2."""
        h1 = np.diag(np.arange(k, dtype=float))
        h2 = np.zeros((k,) * 4)
        for p in range(k):
            h2[p, p, p, p] = -g / 2
            for q in range(k):
                if p != q:
                    h2[p, q, p, q] = h2[p, q, q, p] = -g / 2
                    h2[p, p, q, q] = -g / 4
        return h1, h2

    h1, h2 = pairing_integrals(K, G)
    assert all(np.allclose(h2, h2.transpose(t)) for t in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)])   # eight-fold symmetry
    container = qcd.CanonicalFourCenterHamiltonianContainer(h1, h2.reshape(-1), qcd.ModelOrbitals(K), 0.0, np.zeros_like(h1))
    hamiltonian = qcd.Hamiltonian(container)
    E_cas, wfn = create("multi_configuration_calculator", "macis_cas").run(
        hamiltonian, n_active_alpha_electrons=N // 2, n_active_beta_electrons=N // 2)
    print(f"complete-active-space energy (MACIS) {E_cas:.10f}, exact diagonalization of chapter 7 {E0:.10f}")
    assert abs(E_cas - E0) < 1e-9
    print("leading determinants (2 = doubly occupied level):",
          {d.to_string(): round(c, 4) for d, c in wfn.get_top_determinants(max_determinants=6).items()})
    qubit_op = create("qubit_mapper", "qdk").run(hamiltonian, qcd.MajoranaMapping.jordan_wigner(num_modes=2 * K))
    op = qubit_op.to_interleaved(K)                        # (level, spin) order; the mapper's default is all up, then all down
    from pauli import PauliSum
    terms = {}
    for label, c in zip(op.pauli_strings, op.coefficients):
        terms[label[::-1]] = terms.get(label[::-1], 0) + c  # qubit 0 is the rightmost character there
    H_chem = PauliSum(terms, 2 * K).matrix()[np.ix_(SECTOR, SECTOR)].real
    is_paired = np.array([all(((s >> (7 - 2 * p)) & 1) == ((s >> (6 - 2 * p)) & 1) for p in range(K)) for s in SECTOR])
    print(f"Jordan-Wigner qubit operator: {len(op.pauli_strings)} terms on {2 * K} qubits")
    print(f"seniority-zero block: max |H_chemistry - H_pairing| = {np.abs(H_chem[np.ix_(is_paired, is_paired)] - H[np.ix_(is_paired, is_paired)]).max():.1e}; "
          f"coupling to broken pairs {np.abs(H_chem[np.ix_(is_paired, ~is_paired)]).max():.1e}")
    print("lowest levels, chemistry form:", np.round(np.linalg.eigvalsh(H_chem)[:3], 6), " pairing model:", np.round(evals[:3], 6))
    assert np.abs(H_chem[np.ix_(is_paired, is_paired)] - H[np.ix_(is_paired, is_paired)]).max() < 1e-12
