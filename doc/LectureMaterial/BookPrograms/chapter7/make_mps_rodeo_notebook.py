"""Generate the Section 7.7.8 laboratory on stdout as an unexecuted notebook."""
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
    # Section 7.7.8 · When is a better input worth preparing?

    We want one accepted quantum state with at least $0.9999$ of its probability in the physical ground space. Start from a product, a full-system matrix product state (MPS), or a smaller calculation with the density-matrix renormalization group (DMRG). Should we filter the smaller state immediately after prolongation, refine it or grow the system first?

    **Predict before running.** Rank the inputs by initial ground weight, by number of successful cycles and by expected CNOTs per accepted copy. Will all three rankings agree?

    This is a controlled state-preparation experiment. Initially we know $E_0$. Later we deliberately use a detuned resonance. The energy search in Section 7.5 is a separate experiment. Run all cells in order using NumPy, Matplotlib and IPython with the book folders intact.
    """)
    code("""
    from io import BytesIO
    from pathlib import Path
    import sys
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter7/mps_rodeo.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Open the notebook inside the book or the extracted archive.")
    sys.path[:0] = [str(root/"BookPrograms"/d) for d in
                    ("chapter7", "chapter6", "chapter5", "chapter3", "common")]

    from mps_paths import MODELS, CAPS, SEED_CAPS, Paths, direct, expand
    from mps_projector import projected_circuit
    from mps_rodeo import (GRID, TICK, TARGET, inputs, filter_for, history, first_hit,
                            comparison, hubbard_scan, sample_checks, hubbard_dimer_costs)
    from mps_rodeo_examples import MAIN, plot_convergence, plot_hubbard
    from statevector import StateVector
    from bookplot import plt

    def show(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        display(Image(data=buf.getvalue()))
    """)
    md(r"""
    ## 1. Prepare the same seed for two paths

    | Physical problem | Coarse sector | Appended state | Growth switches on |
    |---|---|---|---|
    | Lipkin, $\varepsilon=2$, $V=-1/3$, $W=-1/4$ | two even-parity doublets | two lower occupations | five new bonds |
    | Pairing, $\xi=g=1$ | two pairs on three levels | empty level | all pair terms involving the fourth level |
    | Heisenberg ring, $J=1$ | one dimer with $S_z=0$ | singlet | two missing links |
    | Hubbard ring, $t=1$, $U=4$ | one dimer with one electron of each spin | interacting dimer ground state | two hopping links |

    The columns of $P$ hold the extra sites fixed. The solver builds the old block with Chapter 3 sweeps. The Chapter 5 circuit prepares the MPS and returns its bond wires to zero. The Hubbard permutation includes fermionic signs. Compare the initial weights and the cost of repeating each loader.
    """)
    code("""
    paths = {name: Paths(name) for name in MODELS}
    print("Model       d   cap  sweeps   seed CNOT  seed weight   full cap   full CNOT   full weight")
    for name, p in paths.items():
        full = direct(name, CAPS[name])
        seed = p.seed
        P = p.ref.P
        d = P.shape[1]
        np.testing.assert_allclose(P.conj().T @ P, np.eye(d), atol=1.e-12)
        assert abs(np.vdot(p.ref.phi0, seed.psi)) > 1-1.e-10
        print(f"{name:11} {d} {seed.chi:5} {seed.sweeps:7} {seed.cnot:11} {p.ref.overlap(seed.psi):12.6f}"
              f" {full.chi:10} {full.cnot:11} {p.ref.overlap(full.psi):13.6f}")
    print("Three-level pairing Hamiltonian")
    print(paths["pairing"].ref.H_low)
    """)
    md(r"""
    ## 2. What does a longer path repair?

    Both paths use $s=\sin^2(\pi t/2T)$. For refinement the starting operator is $A=P(H_{\rm low}-\mu I)P^\dagger$, with $\mu=E_0^{\rm low}+1$. Growth starts from decoupled blocks. Each path finishes at the physical Hamiltonian up to a scalar. Keep the operators fixed and lower the cap on the old block. The residual is computed around the trial state's own energy.

    At $T=40$ use exact exponentials on 320 midpoint slices to separate the seed error from splitting error. Midpoint discretization is still present.
    """)
    code("""
    print("Model       cap   residual    coarse p    final p (refine)   final p (grow)")
    for name, cap in SEED_CAPS.items():
        for chi in (cap//2, cap):
            p = Paths(name, chi)
            weights = [p.ref.overlap(p.evolve(route, 40, 320, exact=True).psi)
                       for route in ("refine", "grow")]
            print(f"{name:11} {chi:3} {p.residual:10.5f} {p.ref.initial_ground_weight:11.6f}"
                  f" {weights[0]:18.6f} {weights[1]:16.6f}")
    """)
    md(r"""
    Why does the rank-one Heisenberg seed retain only half of the probability? Decompose one up and one down spin into a singlet and a triplet. The appended dimer is a singlet. Isotropic growth cannot turn the total-spin-one component into a singlet.

    ## 3. Construct a projected time step on the physical register

    Prolong the real coarse eigenvectors $v_j$. The exponential of $A$ is a product of independent phases on the orthogonal states $Pv_j$. Unprepare each column, apply the all-zero phase and prepare it again. Verify its action on a generic complex superposition. The circuit drops the identity term of the phase, so restore it when comparing amplitudes. This implementation uses the coarse eigensystem and is intended for small systems.
    """)
    code("""
    example = "hubbard"          # change to any key in paths
    p = paths[example]
    tau = .19
    V = expand(example, p.columns)
    circuit = projected_circuit(V, p.values, tau)
    rng = np.random.default_rng(871)
    x = rng.normal(size=len(p.model.H)) + 1j*rng.normal(size=len(p.model.H))
    x /= np.linalg.norm(x)
    actual = circuit.run(StateVector(p.n, expand(example, x))).psi
    actual *= np.exp(-1j*tau*sum(p.values)/2**p.n)
    expected = expand(example, p.projected(x, tau))
    np.testing.assert_allclose(actual, expected, atol=1.e-10)
    count = sum(len(g.qubits) == 2 for g in circuit.gates)
    print("Physical qubits", p.n, "   CNOTs", count, "   norm of difference", np.linalg.norm(actual-expected))
    assert count == p.A_cost
    """)
    code("""
    T, slices = 5, 40
    print("Model        route     initial p   exact slices    digital      prep CNOT")
    for name, p in paths.items():
        for route in ("refine", "grow"):
            approx = p.evolve(route, T, slices)
            exact = p.evolve(route, T, slices, exact=True)
            print(f"{name:11}  {route:7} {p.ref.overlap(p.seed.psi):10.6f} {p.ref.overlap(exact.psi):13.6f}"
                  f" {p.ref.overlap(approx.psi):11.6f} {approx.cnot:13}")
    """)
    md(r"""
    ## 4. Average the accepted ensemble

    Independently on each cycle, choose a signed time $q\tau$ with $q=\pm1,\ldots,\pm32$ equally likely and $\tau=1/8$. For the exact propagator the energy weights after $m$ cycles are $p_j f_K(E_j-E)^m$ before normalization. Test this scalar calculation against the density matrix method. A value `r=0` asks for exact propagation. Positive `r` uses that many symmetric substeps per time interval.
    """)
    code("""
    name, key = "hubbard", "product"
    x = inputs(name)[key]
    f = filter_for(name, r=0)
    grid = TICK*np.arange(1, GRID+1)
    factors = np.cos((f.E-f.E[0])[:, None]*grid/2)**2
    survival = factors.mean(axis=1)
    weights = abs(f.V.conj().T @ x.psi)**2
    exact_rows = history(x, r=0)
    for row in exact_rows:
        raw = weights*survival**row["cycles"]
        np.testing.assert_allclose([row["acceptance"], row["fidelity"]],
                                   [raw.sum(), raw[f.ground].sum()/raw.sum()], atol=1.e-11)
    print("First three gaps", f.E[:3]-f.E[0])
    print("Their initial weights", weights[:3])
    print("One-cycle survival factors", survival[:3])
    """)
    md(r"""
    For digital propagation, $B_q=(I+e^{i E q\tau}U^q)/2$ need not commute with $H$. The code averages $B_q\rho B_q^\dagger$ before normalizing. A fresh draw on the next cycle is independent of reaching it. For $M$ successful cycles the expected cost of one accepted output is

    $$C_{\rm out}=\frac{C_{\rm prep}+c_{\rm ctrl}\,r\,(K+1)\sum_{m=0}^{M-1}P_m/2}{P_M}.$$

    Count the lookup at $M=0$ too. We charge every failed preparation but no scan, classical time or final readout. The following benchmark uses $T=5$, 40 preparation slices and $r=2$.
    """)
    code("""
    data, histories = comparison()
    print("Model       route       p      prep   M    accept    calls    error     CNOTs/output")
    for row in data:
        if row['route'] in MAIN:
            assert row['reached']
            print("{model:11} {route:7} {initial_weight:.5f} {prep:6} {cycles:3} {acceptance:9.5f}"
                  " {calls:8.3f} {error:9.2g} {cnot:11.1f}".format(**row))
    show(plot_convergence(histories))
    """)
    code("""
    # Change the fidelity threshold without rerunning the simulations.
    def report(name, goal):
        for key in inputs(name):
            h = first_hit(histories[name, key], goal)
            if h is None:
                print(key, "no crossing through 100 cycles")
            else:
                print(f"{key:13}  M {h['cycles']:3}  attempts {h['attempts']:6.3f}"
                      f"  CNOTs per output {h['cnot']:10.1f}")
    report("hubbard", TARGET)
    """)
    md(r"""
    The `double` row doubles the full DMRG bond cap. The `simple` row uses the specialized preparation of the earlier chapter examples, including two filled levels for pairing. The VQE controls reuse the optimized angles of Chapter 6. They price a copy after training. The training costs have to be accounted for separately before comparing total workloads.
    """)
    code("""
    for r in data:
        if r["training_evaluations"] or r["route"] == "double":
            print("{model:11} {route:13} training energies {training_evaluations:4}    "
                  "M {cycles:3}    CNOTs/output {cnot:10.1f}".format(**r))
    """)
    md(r"""
    ### One Hubbard state, two tasks

    The original energy experiment in Section 7.5.5 observed **zero hits in 1,000 trials** of Hubbard growth. Would you discard this state as input to a filter? Keep $T=5$ and 40 slices. Build the paths independently, first with the generic MPS loader, then with the six-CNOT dimer circuit. Check their squared overlap. The initial excited population is $1-w_0$. What is its mean energy above $E_0$?

    Now supply $E_0$ to the filter. Compare $w_0$, the probability $P_M$ of accepting an attempt, and the conditional ground weight $\mathcal F$. Predict how many CNOTs the shorter loader saves per accepted output before running the cell.
    """)
    code("""
    d = hubbard_dimer_costs()
    print("Squared overlap", d["overlap"])
    print(f"Mean excess {d['error']:.6f}, excited component alone {d['error']/(1-d['weight']):.5f}")
    print("w0 {weight:.6f}    M {cycles}    P_M {acceptance:.6f}    F {fidelity:.6f}".format(**d))
    print("CNOTs per accepted output, MPS {original_cost:.1f}, direct {simple_cost:.1f}".format(**d))
    print("Saving per attempt {per_attempt}, per output {saving:.1f}".format(**d))
    np.testing.assert_allclose(d["overlap"], 1., rtol=0, atol=1.e-12)
    np.testing.assert_allclose(d["saving"], (344-6)/d["acceptance"], rtol=1.e-10)
    assert d["fidelity"] >= TARGET
    """)
    md(r"""
    ## 5. Why does Hubbard take 77 cycles from the product?

    Exchange the spin blocks by transposing the $6\times6$ matrix of amplitudes. Both species have two particles, so the fermionic sign is positive. The product has weight in the two exchange sectors. Its even component can be prepared with one Hadamard, seven CNOTs and local bit flips. This removes a slowly decaying excitation. Test the parity of the lowest levels and of each input.
    """)
    code("""
    def exchange(v):
        return v.reshape(6, 6).T.ravel()

    f = filter_for("hubbard")
    for energy, vector in zip(f.E[:3], f.V.T[:3]):
        print("Energy", round(energy, 6), "   exchange parity", round(np.vdot(vector, exchange(vector)).real))
    for key in ("product", "even", "MPS", "seed", "grow"):
        x = inputs("hubbard")[key]
        odd = np.linalg.norm(x.psi-exchange(x.psi))**2/4
        populations = abs(f.V.conj().T @ x.psi)**2
        hit = first_hit(histories["hubbard", key])
        print(f"{key:9} odd {odd:.6f}   w0 {populations[0]:.6f}   w1 {populations[1]:.6f}"
              f"   cycles {hit['cycles']:3}   cost {hit['cnot']:.0f}")
    """)
    md(r"""
    ## 6. Separate the step error from the resonance error

    Keep the *same physical times* while increasing the number of substeps. Now set the resonance to the $\chi=8$ variational energy. Is it closer to the ground state or the lowest excited state? Look at both the acceptance probability and the conditional fidelity. Filtering at the wrong energy can produce many successful ancilla measurements.
    """)
    code("""
    hub = list(hubbard_scan())
    show(plot_hubbard(hub))
    for key in ("product", "MPS"):
        for r in (0, 1, 2, 4):
            rows = [row for row in hub if row["route"] == key and row["center"] == "ground" and row["r"] == r]
            hit = first_hit(rows)
            print(key, "substeps", r or "exact", "first crossing", None if hit is None else hit["cycles"])
    for row in hub:
        if row['center'] == "DMRG" and row['cycles'] == 30 and row['route'] in ("product", "MPS"):
            print("{route:8} setting {setting:.6f}   P {acceptance:.6f}   F {fidelity:.6f}".format(**row))
    """)
    md(r"""
    ## 7. Draw individual ancilla outcomes

    The density matrix calculation includes all time choices. Here we draw 4096 independent attempts per input and reject at the first failure. The accepted counts and observed gate totals can be measured. The overlap of each surviving state is available only in simulation. A count of successful attempts cannot certify a fidelity of 0.9999.
    """)
    code("""
    checks = list(sample_checks(repeats=4096))
    print("Model       input   accepted     P(pred)    P(obs)    gates(pred)    gates(obs)")
    for s in checks:
        print("{model:11} {route:7} {accepted:7} {expected_acceptance:12.5f} {acceptance:9.5f}"
              " {expected_cost:13.1f} {sample_cost:13.1f}".format(**s))
    """)
    md(r"""
    ## 8. Spend another step growing or another cycle filtering?

    Change the cost of the growth path separately from that of the controlled evolution. Scan six durations. Each bar includes the price of the failed runs. Holding the duration fixed and halving the growth step isolates the effect of the splitting. The control values in the book use eight growth slices per time unit.
    """)
    code("""
    p = paths["hubbard"]
    durations = [1, 2, 5, 10, 20, 40]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    print("T    slices    exact slices    digital   M    inputs cost    filter cost   total")
    for j, per_unit in enumerate((8, 16)):
        totals = []
        for T in durations:
            x = p.evolve("grow", T, T*per_unit)
            exact = p.evolve("grow", T, T*per_unit, exact=True)
            h = first_hit(history(x))
            if h is None:
                totals.append(np.nan)
                continue
            charge = x.cnot*h["attempts"]
            totals.append(h["cnot"])
            print(f"{T:2} {T*per_unit:7} {p.ref.overlap(exact.psi):14.6f}"
                  f" {p.ref.overlap(x.psi):10.6f} {h['cycles']:3}"
                  f" {charge:12.0f} {h['cnot']-charge:14.0f} {h['cnot']:8.0f}")
        ax.bar(np.arange(len(totals))+(j-.5)*.38, np.array(totals)/1000, .36,
               label=f"{per_unit} slices per time unit", color=("#145D96", "#AF4418")[j])
    ax.set_xticks(np.arange(len(durations)))
    ax.set_xticklabels(durations)
    ax.set(xlabel="Growth time", ylabel="CNOTs per output (thousands)")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.17))
    show(fig)
    """)
    md(r"""
    ## Questions to take away

    1. **Lipkin.** The direct MPS barely reaches the target after one cycle. How stable is that conclusion when you tighten the tolerance or change the time grid?
    2. **Pairing.** Compare growth from two filled levels with growth from three levels. Include the seed cost and use the same final Hamiltonian.
    3. **Heisenberg.** What does omitting the zero eigenvalue of the shifted dimer Hamiltonian do to the refinement cost? Does it change the output state?
    4. **Hubbard.** Compare the even product combination, the two-dimer input, the full MPS and the trained MPS circuit. How many copies would you need to amortize a specified training cost?

    Doubling the DMRG cap already solves all four tiny problems. The experiment isolates mechanisms in state preparation. Evidence of a computational advantage would require a size study with classical preparation, compilation, training, search, noise and verification costs.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
