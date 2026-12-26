"""Generate the Section 6.7.4 laboratory on stdout as an unexecuted notebook."""
from hashlib import sha256
from textwrap import dedent

import nbformat as nbf


def build():
    nb = nbf.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
        "language_info": {"name": "python"},
    })

    def add(kind, text):
        source = dedent(text).strip()
        cell = kind(source)
        cell.id = sha256(source.encode()).hexdigest()[:12]
        nb.cells.append(cell)

    def md(text):
        add(nbf.v4.new_markdown_cell, text)

    def code(text):
        add(nbf.v4.new_code_cell, text)

    md(r"""
    # Section 6.7.4 · When does a DMRG state help VQE?

    Suppose we can afford a short variational circuit. Should we start it on a product state or on a matrix product state (MPS) obtained by the density-matrix renormalization group (DMRG)? What if we use the same classical solver with a larger bond dimension?

    **Predict first.** Does a smaller initial energy error imply fewer iterations, a smaller final error or fewer gates? We test these three predictions separately. Use the four small Hamiltonians of Chapters 3–6. The absolute target is $E-E_0\leq 10^{-3}$. The optimizer never uses the exact answer to choose a step.

    Run the cells in order, keeping the notebook and `BookPrograms` in the same book or extracted package. The calculations use NumPy, Matplotlib and IPython. The only noise comes from simulated measurement shots.
    """)
    code("""
    from io import BytesIO
    from pathlib import Path
    from types import SimpleNamespace
    import sys
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter6/mps_vqe.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Open this notebook inside the book or extracted archive.")
    sys.path[:0] = [str(root/"BookPrograms"/d)
                    for d in ("chapter6", "chapter5", "chapter3", "common")]

    from mps_vqe import CAPS, TARGET, Correction, classical, diagnostics, fit, trial
    from mps_vqe_examples import (INPUTS, SHOTS, paired_inputs, comparison, convergence,
                                  correlations, lipkin_test, sampled_fit, sensitivity)
    from mps_qpe import BITS, spectrum, clock
    from pauli_circuits import gate_counts
    from vqe_readout import Readout
    from bookplot import plt

    def show(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=115, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buf.getvalue()))
    """)
    md(r"""
    ## 1. Solve the classical problem twice

    | Model | Parameters | Sector | Product input | Cap |
    |---|---|---|---|---|
    | Lipkin | $\varepsilon=2,\ V=-1/3,\ W=-1/4$ | even promotions | `0000` | 2 |
    | Pairing | $\xi=g=1$ | two pairs in four levels | `1100` | 2 |
    | Heisenberg ring | $J=1$ | two down spins | `0101` | 2 |
    | Hubbard ring | $t=1,\ U=4$ | two up, two down | `10100101` | 8 |

    For each model, `classical` performs a two-site DMRG calculation with the Chapter 3 matrix product operator and the specified charge. Both bond caps start from the same product. Count sweeps, stored entries (including zeros) and the Schmidt rank across the middle cut. The Hubbard determinant reads `10011001` with the spins of each site together (DMRG) and `10100101` with all up modes first (VQE). Reorder its amplitudes with fermionic swaps. An overall sign is immaterial for one determinant, but relative signs in a superposition matter.
    """)
    code("""
    from orbital_order import reorder_state, spin_order
    site = np.zeros(2**8)
    site[0b10011001] = 1
    spin = reorder_state(site, spin_order(4))
    z = np.argmax(abs(spin))
    assert z == 0b10100101 and np.isclose(abs(spin[z]), 1)
    print(f"site {np.argmax(site):08b} -> spin {z:08b}, amplitude {spin[z].real:+.0f}")
    """)
    code("""
    print("Model       cap  sweeps  entries  rank        energy       error       w0")
    controls = {}
    for name, cap in CAPS.items():
        for chi in (cap, 2*cap):
            row = controls[name, chi] = classical(name, chi)
            print(f"{name:11} {chi:3} {row['sweeps']:7} {row['entries']:8} {row['rank']:5}"
                  f" {row['energy']:13.8f} {row['error']:11.3g} {row['overlap']:8.5f}")
        assert abs(controls[name, 2*cap]['error']) < 1.e-10
    """)
    md(r"""
    ## 2. Check the two circuits before optimizing

    Set `model` to any of the four names. For conventional VQE we load the product with $X$ gates. The other preparation runs the real MPS circuit from Chapter 5. We freeze these gates. In both cases we apply exactly the same independently adjustable rotations $e^{-i\theta_jG_j}$. Inspect the first generator and the circuit cost. The full circuit should reproduce the physical state obtained by rotating only the allowed sector amplitudes. All bond wires must return to zero.

    At zero angles the gradient is $i\langle[G_j,H]\rangle$. Compute it two ways. An exact eigenstate is stationary for every generator. Test this with the larger cap.
    """)
    code("""
    model = "hubbard"
    for cap in (None, CAPS[model], 2*CAPS[model]):
        ref = trial(model, cap)
        ans = Correction(ref)
        p = ans.n_params
        x = np.linspace(.03, .18, p)
        if cap is None:
            print("Product", BITS[model], "   angles", p, "   first G", ans.generators[0].terms)
        circ = ans.circuit(x)
        v = circ.run().psi.reshape(len(ref.psi), -1)
        assert np.linalg.norm(v[:, 1:]) < 1.e-10
        assert abs(abs(np.vdot(ans.state(x), v[:, 0]))-1) < 1.e-10
        assert abs(ans.energy(np.zeros(p))-ref.energy) < 1.e-10
        Hpsi = ref.H.apply(ref.psi)
        comm = [-2*np.vdot(g.apply(ref.psi), Hpsi).imag for g in ans.generators]
        shifts = ans.gradient(np.zeros(p))
        np.testing.assert_allclose(comm, shifts, atol=1.e-10)
        print("cap", cap, " work wires", ref.work, " preparation CNOTs", ref.cnots,
              " full CNOTs and depth", gate_counts(circ)[1:], " gradient norm", f"{np.linalg.norm(shifts):.3g}")
    """)
    md(r"""
    ## 3. Optimize from zero angles

    Try one case by hand before generating the tables. For $p$ independent angles, four shifts per angle and $I$ accepted updates, the total includes $4p(I+1)$ shifted evaluations. The line search can evaluate several trial energies for one accepted state. Look at `at_value` and `energies` in the history. Which one should be used for first reaching the target?
    """)
    code("""
    ref = trial(model, CAPS[model])
    ans = Correction(ref)
    result = fit(ans)
    rejected = result.evaluations - (1 + 4*ans.n_params)*(1 + result.iterations)
    print("Accepted", result.iterations, " rejected", rejected, " evaluations", result.evaluations)
    for step in (result.history[0], result.history[1], result.history[-1]):
        print(step)
    assert rejected >= 0
    """)
    code("""
    dmrg, runs, history = comparison()
    print("Model       input      initial      final      w0    I     N_E  first  CNOT  depth")
    for r in runs:
        hit = r['first_hit'] or '—'
        print(f"{r['model']:11} {r['start']:7} {r['initial_error']:10.6f} {r['error']:10.6f}"
              f" {r['overlap']:7.5f} {r['iterations']:3} {r['evaluations']:7} {hit:6}"
              f" {r['cnot']:5} {r['depth']:6}")
        assert r['error'] <= r['initial_error'] + 1.e-10
    show(convergence(dmrg, history))
    """)
    md(r"""
    The points show accepted energies when first evaluated. The final gradient is counted in the table. Errors below $10^{-6}$ are clipped only in the plot. **Check the Heisenberg row.** Which run stops first, and which one ends closer to the ground state? For Hubbard, compare the total CNOTs if we replayed both exact paths with equal shots per setting. This is a cost estimate conditional on the path.
    """)
    code("""
    for name in CAPS:
        prod, mps = [r for r in runs if r["model"] == name]
        def cost(r):
            return r["evaluations"] * r["cnot"] * r["groups"] * SHOTS
        print(f"{name:11}  ratio of MPS to product CNOTs  {cost(mps)/cost(prod):5.2f}")
    show(correlations(dmrg, runs))
    """)
    md(r"""
    The entropy uses the first two whole sites versus the last two. The Hubbard MPS run retains more ground-state weight even though its central entropy is farther from the exact value. Entropy omits the Schmidt vectors. A state need not approximate the target just because their entropies agree.

    ## 4. Can more layers repair the Lipkin result?

    Each Lipkin generator is $G^+_{ij}=(X_iY_j+Y_iX_j)/2$. Conjugation by $R=(X+Y)/\sqrt{2}$ swaps $X$ and $Y$. Thus $A=R^{\otimes 4}$ commutes with every gate in the layer. Try the following experiment with generic angles. Then compare $a=\langle A\rangle$ with its exact ground-state value.
    """)
    code("""
    R = np.array([[0, 1-1j], [1+1j, 0]])/np.sqrt(2)
    A = np.kron(np.kron(R, R), np.kron(R, R))
    def invariant(v):
        return np.vdot(v, A @ v).real
    E, V = spectrum("lipkin")
    print("Exact ground state", invariant(V[:, 0]))
    for label, ref in paired_inputs("lipkin"):
        ans = Correction(ref, layers=4)
        x = np.random.default_rng(25).normal(size=ans.n_params)
        print(label, "before", round(invariant(ref.psi), 8),
              "after", round(invariant(ans.state(x)), 8))
        assert abs(invariant(ref.psi)-invariant(ans.state(x))) < 1.e-12
    """)
    md(r"""
    Let $e(t)$ denote the lowest eigenvalue of $H+tA$ in the even sector. For every reachable state and every real $t$,

    $$E-E_0\ \geq\ e(t)-t a-E_0.$$

    Plot the right side as a function of $t$. The best bound is at the **maximum**. The routine `lipkin_bound` bisects on the derivative to locate it. Compare the maximum with the achieved energy error. Then add the seventh generator $Z_2 G^+_{01}$, which preserves promotion parity and fails to commute with $A$.
    """)
    code("""
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    ts = np.linspace(-.22, .2, 210)
    even = Correction(ref).idx
    H = ref.H.matrix()
    e = np.array([np.linalg.eigvalsh((H+t*A)[np.ix_(even, even)])[0] for t in ts])
    for r in lipkin_test():
        ax.plot(ts, 1000*(e-ts*r["invariant"]-E[0]), label=r["start"])
        ax.scatter(r["multiplier"], 1000*r["original_error"], color="black", zorder=5)
        print("{start:7} bound {floor:.9f}  achieved {original_error:.9f}"
              "  extended {extended_error:.2g}  CNOTs {cnot}".format(**r))
        assert abs(r['original_error']-r['floor']) < 1.e-10
        assert abs(r['extended_error']) < 1.e-10
    ax.axhline(1000*TARGET, ls=":", color="gray", label="Target")
    ax.set(xlabel="Multiplier t", ylabel="Lower bound on error × 1000", ylim=(-1.5, 2))
    ax.legend(ncol=3, loc="lower center")
    show(fig)
    """)
    md(r"""
    The black points are the one-layer VQE errors. Neither more layers of the original gates nor more optimizer iterations can beat these bounds. The conditional gate changes the accessible family.

    ## 5. Test the optimizer separately

    Use the same eight starting vectors for the two inputs at a given depth, with entries drawn from $\mathcal N(0,0.1^2)$ and seeds 0 through 7. Keep the zero vector separate. Allow 120 updates. Each row shows the median final error and the number of perturbed runs reaching the target or exhausting the iteration budget. Tiny negative differences at roundoff are displayed as zero.
    """)
    code("""
    print("Model       input   layers    zero   median    hits  limit")
    scan = []
    for name in CAPS:
        for layers in ([1, 2, 3] if name == "hubbard" else [1, 2]):
            rows = list(sensitivity(name, layers=(layers,)))
            scan.extend(rows)
            for start in INPUTS:
                zero, *rest = [r for r in rows if r["start"] == start]
                errors = np.array([r["error"] for r in rest])
                hits = sum(errors <= TARGET)
                limits = sum(r["stop"] == "limit" for r in rest)
                print(f"{name:11} {start:7} {layers:4} {max(0.,zero['error']):9.5f}"
                      f" {max(0.,np.median(errors)):8.5f}   {hits}/8   {limits}/8")
    """)
    md(r"""
    The two-layer Heisenberg results give evidence of an optimization problem from zero angles. The two-layer Hubbard results require care because many runs reach the limit. For one extra control, reverse the ordering of the pairing gates. The same set of generators can make a different circuit because some do not commute.
    """)
    code("""
    for start, ref in paired_inputs("pairing"):
        for reverse in (False, True):
            r = fit(Correction(ref, reverse=reverse))
            print(start, "reversed", reverse, "error", f"{r.history[-1]['energy']-ref.E0:.6f}")
    """)
    md(r"""
    ## 6. How expensive is one final energy?

    Measure each qubit-wise commuting group on a shared bit string. A single shot gives the sum of all weighted outcomes in the group. Its variance $v_g$ includes covariances. For $n$ independent shots per group the predicted standard error is $\sqrt{\sum_g v_g/n}$. The table compares it with the standard deviation from 1000 independent measurements of each fixed final state using 4096 shots per setting. The last column estimates the total shots needed for standard error $10^{-3}$ with equal allocation.
    """)
    code("""
    print("Model       input    groups  predicted  empirical   shots for 0.001")
    for r in runs:
        print(f"{r['model']:11} {r['start']:7} {r['groups']:6} {r['predicted_se']:10.5f}"
              f" {r['empirical_se']:10.5f} {r['budget']:17,d}")
    """)
    md(r"""
    Estimating the energy more precisely leaves the variational bias unchanged. For an actual comparison we can measure a difference. Hold the Hubbard MPS input and its optimized output fixed. Allocate shots over **both** states and all settings. For independent measurements the variances add, even when we subtract the two estimates.
    """)
    code("""
    ref = trial("hubbard", 8)
    out = fit(Correction(ref))
    reader = Readout(ref.H)
    var = np.concatenate([reader.variances(x) for x in (ref.psi, out.psi)])
    total = len(var)*SHOTS
    # At least one shot per group. Give leftover shots to largest fractional parts.
    weights = np.sqrt(var)
    quota = (total-len(var))*weights/weights.sum()
    n = 1 + np.floor(quota).astype(int)
    n[np.argsort(-(quota % 1))[:total-n.sum()]] += 1
    assert n.sum() == total
    print("True energy decrease", ref.energy - out.history[-1]["energy"])
    print("Total preparations", total, "   shots per setting", n)
    print("Standard error with equal allocation", np.sqrt(var.sum()/SHOTS))
    print("Standard error with variance-based allocation", np.sqrt((var/n).sum()))
    """)
    md(r"""
    This calculation has access to the exact variances. An experiment needs pilot measurements, and the two states have different preparation costs. How would you change the allocation if the budget were a total number of CNOTs?

    ## 7. Optimize with measured energies

    Simultaneous perturbation stochastic approximation (SPSA) uses a direction $\Delta$ of independent random signs and the gradient estimate

    $$\widehat{\nabla E}=\Delta\,\frac{\widehat E(\theta+c_k\Delta)-\widehat E(\theta-c_k\Delta)}{2c_k}.$$

    Start each one-layer circuit at zero. Use $a_k=0.03/(1+k/10)^{0.602}$ and $c_k=0.1/(1+k)^{0.101}$ for $k=0,\ldots,29$. Match directions across the two inputs and sample independent counts. After the last update take one fresh energy estimate. This costs $(2\times 30+1)Kn$ preparations per run for $K$ settings. There is no intermediate monitoring or selection of the best noisy point.
    """)
    code("""
    shots, steps = SHOTS, 30
    sampled = []
    print("Model       input   preparations   median error    range of true errors")
    for name in CAPS:
        for start, ref in paired_inputs(name):
            ans = Correction(ref)
            group = [sampled_fit(ans, seed, steps=steps, shots=shots) for seed in range(8)]
            sampled.extend(group)
            errors = np.array([r["error"] for r in group])
            count = group[0]["preparations"]
            assert count == (2*steps+1)*shots*len(Readout(ref.H).groups)
            print(f"{name:11} {start:7} {count:12,d} {np.median(errors):13.5f}"
                  f"      [{errors.min():.5f}, {errors.max():.5f}]")
    """)
    code("""
    print("Hubbard, MPS start. Compare the fresh estimate with the simulator expectation.")
    print("seed    estimate     true mean    predicted standard error")
    for r in sampled:
        if r["model"] == "hubbard" and r["start"] == "MPS":
            print(f"{r['seed']:4}   {r['estimate']:10.5f}   {r['energy']:10.5f}   {r['predicted_se']:10.5f}")
    """)
    md(r"""
    This is a single schedule with a fixed budget, so the comparison includes sensitivity to its gain and perturbation scale. In particular a good starting energy can deteriorate. Try smaller gains by passing `gain=.01` to `sampled_fit`. Repeating the study with additional seeds is preferable to picking the best of these eight runs.

    ## 8. Return to the phase-estimation experiment

    For the Hubbard ring, what if we kept the optimized state and used it as input to the eight-bit clock of Chapter 5? Compute the probability of the bin nearest the known $E_0$ and the ground-space weight conditional on reading that bin. This uses the ideal spectral formula. A full resource estimate would add optimization, state preparation on each repeat and controlled evolution.
    """)
    code("""
    bits = 8
    for label, ref in paired_inputs("hubbard"):
        after = fit(Correction(ref)).psi
        for stage, psi in (("input", ref.psi), ("after VQE", after)):
            state = SimpleNamespace(name=ref.name, H=ref.H, psi=psi)
            grid, prob, good = clock(state, bits)
            j = np.argmin(abs(grid-ref.E0))
            w0 = diagnostics(ref.name, psi)["overlap"]
            print(f"{label:7} {stage:10}  w0 {w0:.5f}  bin probability {prob[j]:.5f}"
                  f"  conditional weight {good[j]/prob[j]:.5f}")
            assert abs(good.sum()-w0) < 1.e-10
    """)
    md(r"""
    ## What should we try next?

    1. **Lipkin.** Compute the conserved quantity from the eight amplitudes as in Exercise 6-12. Compare the cost of the seventh rotation with a second unmodified layer.
    2. **Pairing.** Test `reverse=True` on the perturbed starts. Which conclusions persist when the gate order changes?
    3. **Heisenberg.** Explain how the one-layer MPS calculation can take fewer iterations and still leave a higher energy. What changes when a second layer starts away from zero?
    4. **Hubbard.** Repeat the comparison with a cap of four. Compare each hybrid answer with a new classical calculation at twice its own starting cap.

    The four problems are small enough to check by independent diagonalization. The comparisons diagnose initialization, reachability and cost for these circuits. They give no scaling or hardware advantage claim.
    """)
    md(r"""
    ### A question for Chapter 12

    In the Lipkin calculation the reference was a *single* ground-state approximation at a fixed coupling. Imagine keeping the same input circuit while varying the coupling. Would its good energy at the original point guarantee small reconstruction error on the whole family? Explain which density matrix determines a DMRG truncation at one cut and which one describes the ensemble seen by a quantum autoencoder. Section 12.7 tests the distinction.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
