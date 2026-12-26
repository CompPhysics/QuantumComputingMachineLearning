"""Generate the Section 5.6.4 laboratory on stdout as an unexecuted notebook."""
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
    # Section 5.6.4 · From a DMRG sweep to quantum phase estimation

    **When is a more expensive initial state worth preparing?** We will do a two-site density-matrix renormalization group (DMRG) calculation, prepare the resulting matrix product state (MPS) gate by gate and send it through quantum phase estimation (QPE). We can then change three controls independently.

    - The MPS bond cap $\chi$ limits the input state.
    - The number of clock bits $m$ sets the phase resolution.
    - The Trotter step count $r$ changes the unitary measured in the final experiment.

    Work through the cells in order with Python 3, NumPy, Matplotlib and Jupyter. Keep the notebook inside the FYS5419 course tree. These small ideal simulations use the gate library from the book. Site zero is leftmost. All four examples use the parameters in Table 5.6 of the book.
    """)
    code("""
    from io import BytesIO
    from pathlib import Path
    import sys
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter5/mps_qpe.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Open this notebook inside the book or extracted archive.")
    sys.path[:0] = [str(root/"BookPrograms"/d)
                    for d in ("chapter5", "chapter3", "common")]

    from dmrg_models import make_model, exact
    from dmrg import solve
    from mps_tools import schmidt_weights, to_vector
    from mps_preparation import run_preparation, inverse_probability
    from orbital_order import spin_order, reorder_state
    from pauli_circuits import gate_counts
    from mps_qpe import (CAPS, trial, spectrum, clock, analyse, cost,
                         runs_needed, heisenberg_step)
    from mps_qpe_examples import trials, plot_overlaps, plot_hubbard, plot_cost
    from qpe_models import run_qpe
    from bookplot import plt

    def show(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=115, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buf.getvalue()))
    """)
    md(r"""
    ## 1. Prepare the Hubbard input

    The four-site ring has hopping $t=1$, repulsion $U=4$ and two particles of each spin. Begin at $\chi=8$. The local basis is empty, down, up, double. The DMRG sweep sees a matrix product operator and a starting determinant. It has no access to the exact eigenvector.

    For a right-canonical MPS tensor, the incoming bond labels specify orthonormal columns of the isometry $|0,a\rangle\mapsto\sum_{s,b}A^s_{ab}|s,b\rangle$. Reduce each real column with plane rotations, then reverse the sequence to prepare it. The virtual register is reused from site to site. Check its final occupation explicitly.
    """)
    code("""
    model = make_model("hubbard")
    cap = 8
    result = solve(model, cap)
    ranks = [1] + [A.shape[2] for A in result.cores]
    print("Energy after each complete sweep", np.round(result.energies, 9))
    print("Bond dimensions", ranks)
    circuit, psi, leakage = run_preparation(result.cores, spin_major=True)
    print("Physical qubits", 8, "  bond qubits", circuit.n-8)
    print("Gates, CNOTs, depth", gate_counts(circuit))
    print("Probability of nonzero final bond", leakage)
    assert leakage < 1.e-18
    """)
    md(r"""
    For $D_i$ input columns, the number of active qubits is $q_i=\log_2 d+\lceil\log_2\max(D_i,D_{i+1})\rceil$. The implementation retains every Gray-code cycle for each uniformly controlled rotation, even for a zero angle. One cycle on $q_i-1$ control wires costs $2^{q_i-1}$ CNOTs when $q_i>1$. The four-site permutation adds six fermionic swaps at four CNOTs each. These counts describe one synthesis with unrestricted connectivity.
    """)
    code("""
    site_cost = []
    for left, right in zip(ranks, ranks[1:]):
        q = 2 + (max(left, right)-1).bit_length()
        site_cost.append(left*q*2**(q-1))
    print("Site CNOTs", site_cost, "  permutation", 6*4)
    assert sum(site_cost)+6*4 == gate_counts(circuit)[1]
    """)
    md(r"""
    ### Would a permutation of ordinary bits suffice?

    DMRG uses the two spin orbitals of each site together. The phase-estimation circuit puts all up orbitals first. The sign is $(-1)^\nu$, where $\nu$ counts crossings between occupied orbitals. Compare the correctly loaded state with the same coefficients reordered by ordinary swaps. Both have the same probabilities in the occupation basis. Check their weight in the same exact ground state.
    """)
    code("""
    order = spin_order(4)
    site_vector = to_vector(result.cores)
    correct = reorder_state(site_vector, order)
    wrong = reorder_state(site_vector, order, fermionic=False)
    E, V = spectrum("hubbard")             # Independent sector diagonalization for scoring
    ground = V[:, abs(E-E[0]) < 1.e-10]

    def ground_weight(v):
        return float(np.linalg.norm(ground.conj().T @ v)**2)

    np.testing.assert_allclose(psi, correct, atol=1.e-11)
    np.testing.assert_allclose(abs(psi)**2, abs(wrong)**2, atol=1.e-11)
    print("Sector ground energy and gap", E[0], E[1]-E[0])
    print("With fermionic signs", ground_weight(psi))
    print("With ordinary swaps", ground_weight(wrong))
    """)
    md(r"""
    ### Run the preparation backwards

    Supply a physical test state $|\phi\rangle$ and initialize the bond qubits in zero. Verify the all-zero probability after $U_\chi^\dagger$ by running the elementary gates in reverse. How can it equal one on the trial state while the trial energy is still too high? The exact ground state is available here as a small-system check.

    Chapter 12 leaves a latent register free and tests only the trash qubits. Which dimension does its projector have when one or two latent qubits are retained?
    """)
    code("""
    for label, phi in (("prepared", psi), ("ground", ground[:, 0]), ("unsigned", wrong)):
        p0 = inverse_probability(circuit, phi)
        np.testing.assert_allclose(p0, abs(np.vdot(psi, phi))**2, atol=1.e-12)
        print(f"{label:10}  P(all zero)={p0:.6f}")
    """)
    md(r"""
    ## 2. What does a reading certify?

    We evolve with $U=\exp[-i(H-h_I I)t]$ at $t=0.9\pi/\Lambda$ and restore $h_I$ in the decoded energy. The table below uses the signed phase. For accepted clock labels $\mathcal A$, let $f_j$ be the fraction of the Dirichlet distribution of eigenstate $j$ that lies in $\mathcal A$. Then

    $$p=\sum_j |c_j|^2 f_j,\qquad p_0=w_0 f_0,\qquad F_{\mathcal A}=p_0/p.$$

    Here $w_0$ is the ground weight before QPE, $p$ the probability of acceptance, $p_0$ the joint ground and acceptance probability and $F_{\mathcal A}$ the conditional ground weight. We can observe the clock. The split into ground and excited components uses the solution of our small benchmark.

    **Predict** how much the conditional state changes when we go from four to eight clock qubits. First try the Néel determinant. Compare the analytic histogram against a simulation of the whole clock register and explicitly collapse it. The four-bit case applies controlled matrices and inverse-QFT gates. The larger case uses the equivalent spectral FFT implementation.
    """)
    code("""
    reference = trial("hubbard")
    loaded = trial("hubbard", cap)
    np.testing.assert_allclose(loaded.psi, psi, atol=1.e-11)
    print("input     m   k     energy       w0        p       p0       F")
    for label, state in [("Néel", reference), ("MPS", loaded)]:
        for m in (4, 8):
            a = analyse(state, m)
            grid, p, joint = clock(state, m)
            qpe = run_qpe(state.H, state.psi, m, method="circuit" if m==4 else "spectral")
            k = a["bin"]
            np.testing.assert_allclose(grid, qpe.E, atol=1e-11)
            np.testing.assert_allclose(p, qpe.distribution(), atol=1e-11)
            np.testing.assert_allclose(ground_weight(qpe.collapse(k)), a["fidelity"], atol=1e-10)
            print(f"{label:8} {m:2} {k:3} {grid[k]:10.5f} {state.overlap:8.5f}"
                  f" {p[k]:8.5f} {joint[k]:8.5f} {a['fidelity']:8.5f}")
    show(plot_hubbard(reference))
    """)
    md(r"""
    The high four-bit peak of the Néel state contains substantial excited-state weight. Its decoded energy misses the true ground energy by more than $0.5$. The eight-bit peak is smaller and much cleaner. In a new problem the position of the ground energy would itself need to be established.

    ### Change the rule for acceptance

    The nearest-bin rule always returns an index. An energy interval of fixed half-width $\epsilon$ can contain zero, one or many grid points. Compare both rules for the same initial state. A dash indicates that there is no possible accepted reading.
    """)
    code("""
    tolerance = 0.1
    print(" m    spacing   nearest p   bins   window p   window F  mean runs")
    for m in range(4, 12):
        one = analyse(loaded, m)
        a = analyse(loaded, m, tolerance=tolerance)
        end = (f"{a['fidelity']:10.6f} {a['mean_runs']:9.3f}"
               if a["probability"] else "         -         -")
        print(f"{m:2} {a['spacing']:10.5f} {one['probability']:11.5f}"
              f" {a['bins']:6} {a['probability']:10.5f} {end}")
    """)
    md(r"""
    ## 3. Repeat for all four Hamiltonians

    Each cap starts a new sweep. `ref` denotes a directly prepared basis ket. A rank-one DMRG solution can be a different product, especially when two configurations tie in energy. A single basis ket costs only $X$ gates in the final ordering.

    | Model | Direct reference | Sector |
    |---|---|---|
    | Lipkin | 0000 | Even number of promotions |
    | Pairing | 1100 | Two pairs, seniority zero |
    | Heisenberg | 0101 | Total $S^z=0$ |
    | Hubbard | 10100101 | Two up and two down, spin-major order |

    We compare all inputs at eight clock bits. The sector gap $\Delta$ bounds how much weight can lie above the ground energy. The Schmidt spectrum of the exact state in the DMRG order gives a complementary upper bound on the attainable ground weight for these nondegenerate examples.
    """)
    code("""
    inputs = trials()
    rows = [analyse(state, 8) for state in inputs]
    print("model        cap  CNOTs    w0       p        F      mean  R95")
    for a in rows:
        print(f"{a['model']:12} {str(a['chi']):>3} {a['prep_cnot']:6}"
              f" {a['overlap']:8.5f} {a['probability']:8.5f} {a['fidelity']:8.5f}"
              f" {a['mean_runs']:6.2f} {a['runs95']:4}")
    show(plot_overlaps(rows))
    """)
    code("""
    print("model        cap    lower    actual     upper")
    for name, chi in (("heisenberg", 2), ("hubbard", 8)):
        tr = next(t for t in inputs if t.name == name and t.chi == chi)
        mod = make_model(name)
        energy, target = exact(mod)         # Chapter 3 site order, including Hubbard
        lower = max(0., 1-(tr.energy-energy)/tr.gap)
        upper = min(sum(schmidt_weights(target, mod.d, i)[:chi]) for i in range(1, mod.L))
        print(f"{name:12} {chi:3}   {lower:7.5f}  {tr.overlap:7.5f}  {upper:7.5f}")
        assert lower-1.e-10 <= tr.overlap <= upper+1.e-10
    """)
    md(r"""
    **Can more bits reduce the probability of the nearest bin?** Use an exact Lipkin input. Track the decoded energy as well as the bin index. Explain the change from eight to ten bits using the distance to the same grid point in units of the grid spacing.
    """)
    code("""
    lip = trial("lipkin", 3)
    print(" m     k    decoded E    offset in bins   nearest p    p within 0.1")
    for m in range(8, 12):
        a = analyse(lip, m)
        u = abs(a["bin_energy"]-lip.E0)/a["spacing"]
        print(f"{m:2} {a['bin']:5} {a['bin_energy']:12.7f} {u:13.5f}"
              f" {a['probability']:13.6f} {analyse(lip, m, .1)['probability']:13.6f}")
    """)
    md(r"""
    ### Move the grid, keep the state

    Use the exact Hubbard ground state at eight bits. Predict the effect on the input weight $w_0$, the nearest-bin probability $p$ and the conditional fidelity $F$ of **raising the energy origin by half a bin**. Keep $m$ and $t$ fixed. The shift enters both the phase in the controlled evolution and the decoding of energies.

    What changes if success requires a reading within $0.05$ of the exact energy? After checking the prediction, try the reference determinant by changing the cap to `None`. In the comparison with rodeo in Chapter 7, the corresponding quantities are $w_0$, $P_M$ and $\mathcal F_M$.
    """)
    code("""
    prepared = trial("hubbard", 16)
    spacing = analyse(prepared, m=8)["spacing"]
    print("shift/bins    k     energy       w0       p       F    bins within 0.05    p       F")
    for fraction in (0., .5, 1.):
        shift = fraction*spacing
        row = analyse(prepared, m=8, origin_shift=shift)
        window = analyse(prepared, m=8, tolerance=.05, origin_shift=shift)
        print(f"{fraction:9.1f} {row['bin']:5} {row['bin_energy']:10.5f}"
              f" {row['overlap']:8.4f} {row['probability']:7.4f} {row['fidelity']:7.4f}"
              f" {window['bins']:12} {window['probability']:12.4f} {window['fidelity']:7.4f}")
    """)
    md(r"""
    A full bin changes the index and recovers the original peak probability here. For an empty window `nan` means the conditional fidelity is undefined. What does this imply for the number of shots needed to obtain a qualifying reading?

    ## 4. Pay for every preparation

    A fresh trial is required for each independent run. With acceptance probability $p$, the mean wait is $1/p$ and the chance of at least one accepted reading in $R$ trials is $1-(1-p)^R$. Estimate the latter by sampling independent groups of experiments. **This is a confidence about observing a bin.** It gives no guarantee that the conditional ground weight is 95 percent.
    """)
    code("""
    rng = np.random.default_rng(6064)
    for state in (reference, loaded):
        p = analyse(state, 8)["probability"]
        R = runs_needed(p)
        hit = rng.binomial(R, p, size=20000) > 0
        print("Cap", state.chi, "R95", R, "predicted", round(1-(1-p)**R, 5),
              "sampled", round(hit.mean(), 5))
    """)
    md(r"""
    ### How expensive is an avoided QPE run?

    Assign the same cost $B$ to all controlled powers and the inverse QFT **together** for a model at a fixed clock size. Before minimizing $(B+C_\chi)/p_\chi$, apply any fidelity requirement. The following plot uses the direct reference as the denominator. A curve below one saves CNOTs on average relative to repeated direct preparations. The plot itself contains all caps above one and the reference. The table applies your chosen fidelity cut.

    These hypothetical $B$ values let us compare decision thresholds before selecting a simulation algorithm. They exclude error correction, noise, routing and the classical cost of finding and compiling the state.
    """)
    code("""
    hub = [a for a in rows if a["model"] == "hubbard"]
    a, b = [next(row for row in hub if row["chi"] == chi) for chi in (4, 8)]
    crossing = ((a["probability"]*b["prep_cnot"]-b["probability"]*a["prep_cnot"]) /
                (b["probability"]-a["probability"]))
    print("Equal mean cost for caps 4 and 8 at B =", round(crossing, 2))
    np.testing.assert_allclose(cost(a, crossing), cost(b, crossing))
    min_fidelity = .999
    allowed = [row for row in hub if row["fidelity"] >= min_fidelity]
    print("    B    best input    mean CNOTs per accepted reading")
    for B in (100, 1000, 10000, 20000, 100000):
        if not allowed:
            print("No input meets the fidelity target.")
            break
        best = min(allowed, key=lambda row: cost(row, B))
        print(f"{B:6} {str(best['chi']):>10} {cost(best,B):20.1f}")
    show(plot_cost(hub))
    """)
    md(r"""
    ## 5. Replace exact evolution by a product formula

    Use the four-spin Heisenberg ring, the Pauli ordering of Table 5.8 and $m=8$. One controlled first-order step uses 48 CNOTs. The base unitary has $r$ such steps. All powers together take $255$ base calls. The inverse QFT costs 68 CNOTs in this decomposition.

    We now simulate powers of the **implemented** unitary, project the conditional vector onto the original ground state, and keep the original energy target $k=77$. The histogram mode need not be that bin. Try $\chi=2$ and $\chi=4$. Which circuit would you use if the required fidelity were $0.9999$?
    """)
    code("""
    heis = trial("heisenberg", 4)
    print(" r  mode   target p  conditional F   clock CNOTs   mean CNOTs")
    for r in (1, 2, 4, 8, 16, 32):
        a = heisenberg_step(heis, r)
        print(f"{r:2} {a['mode']:5} {a['probability']:10.6f} {a['fidelity']:13.6f}"
              f" {a['clock_cnot']:13} {a['expected_cnot']:13.1f}")
        assert a["bin"] == 77 and a["clock_cnot"] == 48*r*255+68
    """)
    md(r"""
    ## Questions for discussion

    1. Explain the large difference between the Néel input and the rank-one Hubbard sweep. Does the energy alone reveal it?
    2. Change the fixed tolerance and the fidelity requirement. Does the cap that maximizes $w_0$ also minimize expected CNOTs?
    3. In Chapter 4 the MPS was repeatedly truncated during evolution. At which stage does $\chi$ enter the phase-estimation experiment here?
    4. What independent information would you use to select a window if $E_0$ were unknown? Explain how a peak produced by a nearby excited state might otherwise be misidentified.

    The exact ground energy and the ground-space projector are scoring tools. The variational sweep and gate synthesis do not require them. A calculation that already meets the target accuracy classically has no need for a second energy measurement. See `BookPrograms/chapter5/validate_mps_qpe.py` for checks using independent propagation and explicit clock states.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
