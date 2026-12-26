"""Build the Section 4.12 laboratory. Redirect stdout to tebd_circuits.ipynb."""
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
    # Section 4.12 · Time-evolving block decimation and quantum circuits

    **If a circuit and a matrix product state apply exactly the same gates, why can they predict different magnetizations?**

    Work out one Heisenberg bond by hand, then try the Lipkin, pairing, Heisenberg and Hubbard models. We will distinguish product-formula error from errors introduced when a matrix product state (MPS) is compressed. We will also prepare a correlated state using DMRG and finish with forty spins, where we can no longer check our work by diagonalizing the full Hamiltonian.

    Run the cells in order with Python 3, NumPy, Matplotlib and Jupyter. Keep `BookPrograms` and `Notebooks` together in the book folder or extracted archive. All circuits use the book's ideal state-vector simulator. Site zero is on the left. We set $\hbar=1$.
    """)
    code("""
    import sys
    from io import BytesIO
    from pathlib import Path
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter4/tebd.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Start Jupyter inside the book or the extracted archive.")
    sys.path[:0] = [str(root/"BookPrograms"/p)
                    for p in ("chapter4", "chapter3", "common")]

    from tebd import TEBD
    from tebd_models import make_model, layers, schedule, step_circuit
    from tebd_examples import (CAPS, initial_vector, compare, pair_limit, two_time_loss, correlated_quench,
                               chain_trace, compare_traces, plot_models, plot_chain)
    from pauli_circuits import gate_counts
    from mpo_pauli import mapped_pauli
    from statevector import StateVector
    from mps_tools import to_vector
    from bookplot import plt

    def show(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=115, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buf.getvalue()))
    """)
    md(r"""
    ## 1. Apply a bond gate and look at the singular values

    With $J=1$ and just two spins, $H=\mathbf S_0\cdot\mathbf S_1$ has **one** bond. There is no product-formula error. From $|01\rangle$ the amplitudes of $|01\rangle$ and $|10\rangle$ after a time $\tau$ are $e^{i\tau/4}\cos(\tau/2)$ and $-i e^{i\tau/4}\sin(\tau/2)$.

    For the first update the exterior bond dimensions are one. The matrix of amplitudes has one row for each value of the first spin and one column for each value of the second. Its squared singular values are the Schmidt probabilities. **Predict** which spin configuration survives a rank-one truncation for $\tau=0.4$.
    """)
    code("""
    tau = 0.4
    two = make_model("heisenberg", L=2, periodic=False)
    [(i, j, gate)] = schedule(two, tau)
    M = (gate @ initial_vector(two)).reshape(2, 2)
    U, lam, Vh = np.linalg.svd(M, full_matrices=False)
    w = lam[1]**2
    kept = (U[:, :1]*lam[:1]) @ Vh[:1] / np.sqrt(1-w)
    exact = np.exp(0.25j*tau)*np.array([0, np.cos(tau/2), -1j*np.sin(tau/2), 0])
    np.testing.assert_allclose(M.ravel(), exact, atol=1e-13)
    rank_one = TEBD(two, chi=1).apply(i, j, gate)
    np.testing.assert_allclose(to_vector(rank_one.cores), kept.ravel(), atol=1e-13)
    print("Amplitudes after the gate\\n", M.round(5))
    print("Schmidt probabilities", (lam**2).round(6))
    print("Discarded probability", round(w, 6))
    print("Normalized retained state", kept.ravel().round(5))
    """)
    md(r"""
    ### One basis for two times

    At $t=0.4$ and $\pi-0.4$ we obtain two pure states of the same two spins. Keep just one basis vector on spin 0. Should we diagonalize the reduced state separately at each time or use one basis for both? Chapter 12 asks a similar question when one encoder must admit a whole family of inputs. Here the other spin is the environment.

    Predict the loss if both times occur equally often. Change the prior and explain which spin state a common projector will keep.
    """)
    code("""
    for prior in (0.5, 0.75, 1.0):
        blocks, rho, adaptive, shared = two_time_loss(tau=tau, prior=prior)
        print(f"p(first)={prior:.2f}, adaptive loss={adaptive:.6f}, shared loss={shared:.6f}")
        print("Mean block probabilities", rho.diagonal().real.round(6))
        assert shared >= adaptive - 1.e-13
        if prior == 0.5:
            np.testing.assert_allclose(rho, np.eye(2)/2, atol=1.e-13)
    """)
    md(r"""
    ### Does a smaller step cure the error?

    Fix $T=1$ and make $r$ steps with $\chi=1$. At every step the updated MPS discards the amplitude needed for the two spins to exchange. Check Eq. (4.73) and compare the sum of discarded probabilities with the **vector distance bound** $\sum_k \sqrt{2-2\sqrt{1-w_k}}$. Infidelity $1-F$ is a different observable, with $F=|\langle\psi_{\rm ex}|\psi_\chi\rangle|^2$.
    """)
    code("""
    print(" r     sum(w)    bound    distance    1-F")
    for r in (2, 4, 8, 16, 32, 64):
        a = pair_limit(r)
        np.testing.assert_allclose(a["sum_loss"], r*np.sin(0.5/r)**2, atol=1e-13)
        np.testing.assert_allclose(1-a["fidelity"], np.sin(0.5)**2, atol=1e-13)
        print(f"{r:2}   {a['sum_loss']:.6f}  {a['distance_bound']:.6f}"
              f"   {a['compression']:.6f}  {1-a['fidelity']:.6f}")
    """)
    md(r"""
    ## 2. Build two implementations of the same step

    A site is one Lipkin doublet, one pair level, one spin or one **whole** Hubbard site. Use $A=(01,23)$, $B=(02,13)$, $C=(03,12)$ and $D$ for all on-site terms. In a symmetric step take half steps out to the last layer, the last layer once, then return in reverse. The entries in a layer commute. Compiling each physical generator into its commuting Pauli rotations adds no new splitting error.

    | Model | Start | Layers | Conserved sector | Observable |
    |---|---|---|---|---|
    | Lipkin | 0000 | D A B C | Even number of promotions | Upper-shell fraction |
    | Pairing | 1100 | D A B C | Two pairs | Fraction of pairs on levels 2 and 3 |
    | Heisenberg ring | 0101 | A C | Total $S^z=0$ | Staggered magnetization per spin |
    | Hubbard ring | 2121 | D A C | $N_\uparrow=N_\downarrow=2$ | Double occupation per site |

    First check each sum of embedded terms against the independent Chapter 3 Hamiltonian. Then count gates at each order. These logical circuits assume unrestricted connectivity and retain separate rotations, including at step boundaries. Preparation and readout are excluded.
    """)
    code("""
    print("model       initial   qubits   Lie CNOTs   Strang CNOTs   Strang depth")
    for name in CAPS:
        m = make_model(name)
        H = mapped_pauli(m).matrix()
        H_layers = sum(term.matrix() for layer in layers(m) for _, _, _, term in layer)
        np.testing.assert_allclose(H_layers, H, atol=1e-13)
        lie, _ = step_circuit(m, .1, order=1)
        strang, _ = step_circuit(m, .1, order=2)
        start = "".join(map(str, m.start))
        print(f"{name:11} {start:8} {strang.n:4} {gate_counts(lie)[1]:11}"
              f" {gate_counts(strang)[1]:14} {gate_counts(strang)[2]:14}")
    """)
    md(r"""
    ### A phase that matters

    The pairing site energies include the diagonal interaction. At $\xi=g=1$, the coefficient of the identity in the Pauli sum is 5. The rotation circuit omits it and returns its phase separately. Try changing `name` to `"hubbard"`, for which that coefficient is 4. Which diagnostics would detect an omitted phase in a controlled evolution?
    """)
    code("""
    name, dt = "pairing", .1
    m = make_model(name)
    state = TEBD(m, chi=None)
    for term in schedule(m, dt):
        state.apply(*term)
    v = to_vector(state.cores)                    # Small-system diagnostic only
    step, phase = step_circuit(m, dt)
    q = StateVector(step.n, initial_vector(m))
    step.run(q)
    print("Scalar phase", phase.round(6))
    print("Distance without the phase", np.linalg.norm(v-q.psi))
    print("Largest probability difference", np.max(abs(abs(v)**2-abs(q.psi)**2)))
    q.psi *= phase
    print("Distance with the phase", np.linalg.norm(v-q.psi))
    np.testing.assert_allclose(v, q.psi, atol=1e-12)
    """)
    md(r"""
    ### A sign that depends on the configuration

    In the Hubbard encoding the digits 0, 1, 2, 3 mean empty, down, up and doubly occupied. For the closing hop the MPS moves a whole site with the exchange phase $(-1)^{N_sN_t}$, applies a two-site gate and undoes the moves. The circuit keeps the orbitals fixed and uses a Jordan–Wigner string across the intervening orbitals.

    Count the particles strictly between the two hopping **orbitals** for $0312\to2310$ and $2013\to3012$. The first crosses three particles. For the second, remember the up spin on the last site. In each example only one spin species can hop.
    """)
    code("""
    hub = make_model("hubbard")
    tau = 0.2
    [closing] = [term for term in schedule(hub, tau, order=1) if term[:2] == (0, 3)]
    for source, dest, sign in [("0312", "2310", -1), ("2013", "3012", 1)]:
        psi = TEBD(hub, chi=None, start=list(map(int, source)))
        psi.apply(*closing)
        amplitude = to_vector(psi.cores)[int(dest, 4)]
        np.testing.assert_allclose(amplitude, sign*1j*np.sin(tau), atol=1e-12)
        print(source, "->", dest, "amplitude", amplitude.round(6),
              "probability", round(abs(amplitude)**2, 6))
    """)
    md(r"""
    ## 3. Separate the three distances at fixed final time

    Diagonalization gives $\psi_{\rm ex}$, the circuit gives $\psi_{\rm circ}$, and TEBD gives $\psi_\chi$. Compare the Euclidean distances

    $$d_{\rm split}=\|\psi_{\rm circ}-\psi_{\rm ex}\|_2,\qquad
    d_{\rm comp}=\|\psi_\chi-\psi_{\rm circ}\|_2,\qquad
    d_{\rm tot}=\|\psi_\chi-\psi_{\rm ex}\|_2.$$

    **Predict** the ratio of the splitting errors for ten and twenty steps at $T=1$ for each order. The first pass uses `chi=None` to remove deliberate MPS truncation. The second reproduces Table 4.23 and examines a deliberately small bond cap.
    """)
    code("""
    print("model        order    d(10)       d(20)     ratio   observed order")
    largest = 0.
    for name in CAPS:
        for order in (1, 2):
            series = [compare(make_model(name), r, T=1., caps=(None,), order=order)
                      for r in (10, 20)]
            a, b = (run[-1]["splitting"] for run in series)
            largest = max(largest, max(row["compression"] for run in series for row in run))
            print(f"{name:11} {order:4}  {a:11.7f} {b:11.7f} {a/b:8.3f} {np.log2(a/b):11.3f}")
    print("Largest uncapped distance to the circuit", largest)
    assert largest < 1e-10
    """)
    code("""
    print("model       chi  CNOTs    split     comp      total    S(exact)  S(MPS)  sum(w)")
    for name, cap in CAPS.items():
        row = compare(make_model(name), steps=10, caps=(cap,))[-1]
        print(f"{name:11} {cap:3} {row['cnot']:6}  " +
              " ".join(f"{row[k]:8.5f}" for k in ("splitting", "compression", "total",
                                                    "exact_S", "mps_S", "sum_loss")))
        assert row["mps_S"] <= np.log2(cap)+1e-11
    """)
    md(r"""
    ### Change one control at a time

    **Predict before refining.** Compare the exact entropy for the Heisenberg ring above with $\log_2 2=1$ bit. Can halving the step at fixed $\chi=2$ give the exact state? Which of the three distances should fall by a factor of four? Can the total error grow even as the sum of discarded weights decreases?

    Vary the cap while holding the time grid fixed. Then repeat with twice as many steps. The entropy is measured at the physical half-chain cut in bits. `peak` includes temporary bonds while exchanging sites. `max |ΔO|` is the largest **MPS versus circuit** difference in the chosen observable over all sampled times. Charge leakage is the probability outside the sector in the table.

    Try `"hubbard"` with caps $(4,8,12,16)$ or `"lipkin"` with $(1,2,3,4)$. The maximum possible physical rank for four sites is $d^2$. If a cap cuts through degenerate Schmidt values, the retained directions can depend on the numerical factorization.
    """)
    code("""
    chosen, caps, T = "heisenberg", (2, 3, 4), 1.
    print("steps cap peak   d_split   d_total    sum(w)    max |ΔO|     leakage")
    for r in (10, 20):
        samples = compare(make_model(chosen), r, T=T, caps=caps)
        for cap in caps:
            run = [row for row in samples if row["chi"] == cap]
            a = run[-1]
            gap = max(abs(b["mps_O"]-b["circuit_O"]) for b in run)
            print(f"{r:4} {cap:4} {a['peak']:4}   {a['splitting']:.6f}  {a['total']:.6f}"
                  f"  {a['sum_loss']:.6f}   {gap:.6f}   {max(b['leakage'] for b in run):8.1e}")
    """)
    md(r"""
    ## 4. Which measurements reveal compression?

    For each model, measure the diagonal observable listed above at $\delta=0.1$ through $T=2$. In the Heisenberg example total $S^z$ is conserved. Can the staggered magnetization still be wrong? Compare this with the Lipkin upper-shell population. The small-system curves use ideal expectation values with no sampling uncertainty.
    """)
    code("""
    trajectories = [a for name in CAPS for a in compare(make_model(name), 20, T=2.)]
    show(plot_models(trajectories))
    print("model          observable at T=1       exact    circuit        MPS")
    for row in trajectories:
        if row["k"] == 10 and row["chi"] != "full":
            print(f"{row['model']:30}" + "".join(f"{row[k]:11.6f}" for k in
                                                  ("exact_O", "circuit_O", "mps_O")))
    """)
    md(r"""
    ## 5. Prepare a correlated state and change the pairing strength

    At $g=0.3$ the ground state is already a superposition of pair configurations. Chapter 3 provides both `dmrg.solve` and the sequential preparation from the MPS isometries. The function below passes a copy of the converged tensors to TEBD, checks preparation against the same vector, then uses $g=1$ for all subsequent gates. Exact evolution uses that **same input**, so it tests propagation independently of the preparation.

    Compare with the determinant $|1100\rangle$ at $T=1$. Try setting the initial and final strengths equal. In that case what should an exact ground state do? Why can a finite-step circuit still change a population?
    """)
    code("""
    quench = correlated_quench(initial_g=.3, final_g=1., chi=4, T=1., steps=10)
    print("time   exact     circuit    MPS       distance to circuit")
    for row in quench[::2]:
        print(f"{row['time']:4.1f}  {row['exact_O']:.6f}  {row['circuit_O']:.6f}"
              f"  {row['mps_O']:.6f}  {row['compression']:.2e}")
    assert max(a["compression"] for a in quench) < 1e-10
    """)
    md(r"""
    ## 6. Forty spins without a state vector

    Start an **open** Heisenberg chain in the Néel state. The middle cut separates sites 0–19 from sites 20–39. Both $S$ and $\langle S^z_{20}\rangle$ come from the MPS itself. For an even site the staggered sign in `chain_trace` is positive. A full vector at complex double precision would occupy $16\cdot 2^{40}$ bytes. The MPS entry count below excludes work arrays and charge labels.

    First refine $\chi$ at fixed step size, then halve the step at $\chi=32$. Treat the last curve as a convergence check. There is no exact reference here.
    """)
    code("""
    chain, traces = [], {}
    settings = [(4, .1), (8, .1), (16, .1), (32, .1), (32, .05)]
    print("cap    dt    S (bits)   local spin   tensor entries")
    for cap, dt in settings:
        run = chain_trace(L=40, chi=cap, dt=dt, steps=round(4/dt))
        traces[cap, dt] = run
        chain.extend(run)
        end = run[-1]
        print(f"{cap:3}  {dt:5.2f}   {end['entropy']:.6f}   {end['signed_sz']:10.6f}"
              f"   {end['entries']:10}")
    show(plot_chain(chain))
    """)
    md(r"""
    ### Where would you stop trusting a curve?

    Use the first time that two successive caps differ by more than $0.01$ in the local spin as a practical warning. The last row keeps $\chi=32$ and halves the step. Compare all rows at the coarser sampling times. A missing crossing means the tolerance held at those times. Change the tolerance. Is the conclusion the same for entropy? Agreement between two approximations alone cannot supply an error bound.
    """)
    code("""
    tol = 0.01
    print("       (cap, dt) comparison   final |Δspin|  max |Δspin|  max |ΔS|  first above tol")
    for low, high in zip(settings, settings[1:]):
        d = compare_traces(traces[low], traces[high], tol)
        print(f"{str(low):>11} vs {str(high):>11}   {d['final_spin']:12.6f}"
              f"  {d['max_spin']:11.6f}  {d['max_entropy']:8.5f}  {d['first_above']}")
    """)
    md(r"""
    ## Further experiments

    1. Budget 1,000 CNOTs for evolution to $T=1$. For each model, divide by the cost per step at each order and round down. Which product formula gives a smaller error at this budget?
    2. Evolve an uncapped MPS forward, then run the inverse gates in reverse order. Repeat after truncation. Which part of this process is irreversible?
    3. Open the Hubbard ring with `make_model("hubbard", periodic=False)`. Which CNOTs disappear? Recompute the exact reference as well, since the Hamiltonian has changed.

    **Reproducibility.** The local updates are in `tebd.py` and the shared Hamiltonian layers and circuit compiler in `tebd_models.py`. Run `python3 BookPrograms/chapter4/validate_tebd.py` from the course directory for independent checks. The tables and both figures can be regenerated with `python3 BookPrograms/chapter4/tebd_examples.py`.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
