"""Build the Chapter 3 laboratory. Redirect stdout to mpo_circuits.ipynb."""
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
    # Section 3.10 · From matrix product operators to quantum circuits

    **Which orbital order should we use for the four-site Hubbard ring?** The answer depends on whether we want to contract a matrix product operator (MPO), prepare a matrix product state (MPS), or evolve the state on a machine with a specified connectivity.

    We begin with the four Hamiltonians from Section 3.9. We then change the orbital order, find a sign error that occupation measurements cannot detect, and compile the same time step on a line. The last experiment compares two errors that can survive a correct encoding.

    Run the cells in sequence with Python 3, NumPy, Matplotlib and Jupyter. Keep the notebook inside the repository or the extracted archive. The simulations use the book's own gate and state-vector classes. No quantum hardware or external quantum SDK is required.
    """)
    code("""
    import sys
    from pathlib import Path
    from io import BytesIO
    from collections import Counter
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p/"BookPrograms/chapter3/mpo_pauli.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Open the notebook from inside the unpacked book tree.")
    sys.path[:0] = [str(root/"BookPrograms"/d) for d in ("chapter3", "common")]
    from dmrg_models import make_model, exact
    from dmrg import solve
    from mps_tools import sequential, schmidt_weights, to_vector
    from mpo_pauli import (mpo_to_pauli, mapped_pauli, projected_jw,
                           operator_ranks, max_difference)
    from orbital_order import (reorder_pauli, reorder_state, spin_order, adjacent_swaps,
                               gadget_step, grouped_hubbard, split_hubbard, step_cost,
                               hubbard_leakage, sorted_terms)
    from pauli import string_matrix
    from pauli_circuits import gate_counts
    from line_gadgets import zz_rotation, line_step
    from statevector import StateVector
    from mpo_circuits import (ORDERS, hubbard_orders, plot_ranks, plot_ladder,
                              scan_summary, sequence_test)
    from order_scan import minimizing_orders, scan
    import matplotlib.pyplot as plt

    def show(fig):
        with BytesIO() as f:
            fig.savefig(f, format="png", dpi=120, bbox_inches="tight")
            display(Image(data=f.getvalue()))
        plt.close(fig)

    print("Python", sys.version.split()[0], "  NumPy", np.__version__)
    """)
    md(r"""
    ## 1. Read one Pauli word without a full Hamiltonian

    A local MPO tensor has indices `[left, right, output, input]`. To find one coefficient, contract each block with the requested local word using $\mathrm{Tr}(P^\dagger W_{ab})/d$. Then multiply the resulting bond matrices. Mode 0 is always the leftmost bit.

    In site order an up fermion hopping from site 1 to site 0 crosses the down orbital on site 0. Predict the coefficients of `XZXIIIII` and `XIXIIIII`. For the closing bond the endpoints are wires 0 and 6. How many parity factors lie between them?
    """)
    code("""
    def coefficient(mpo, word):
        prefix = np.ones(1, complex)
        for W in mpo:
            d = W.shape[-1]
            m = d.bit_length() - 1
            if len(word) < m:
                raise ValueError("Too few Pauli letters")
            P = string_matrix(word[:m])
            word = word[m:]
            B = np.einsum("st,abst->ab", P.conj(), W) / d
            prefix = prefix @ B
        if word:
            raise ValueError("Too many Pauli letters")
        return prefix.item()

    hub = make_model("hubbard")
    Hsite = mpo_to_pauli(hub.mpo)
    for word in ("XZXIIIII", "XIXIIIII", "YZYIIIII", "XZZZZZXI", "ZZIIIIII", "IIIIIIII"):
        value = coefficient(hub.mpo, word)
        print(word, "  ", value.real)
        np.testing.assert_allclose(value, Hsite.terms.get(word, 0), atol=1e-12)
    """)
    md(r"""
    The two hopping paths combine into $-t(XZX+YZY)/2$. Omitting the intervening $Z$ produces a different operator. The identity coefficient is $4U/4=4$ for $U=4$. It contributes to the energy and to the phase of an evolving vector.

    **A scaling check.** Take the open chain of forty spins from Chapter 3. There are 39 bonds and three words per bond. Extracting this expansion requires only small local blocks. A product of local sums such as $\bigotimes_i(X_i+Z_i)$ would instead generate exponentially many words even with MPO dimension one.
    """)
    code("""
    chain = make_model("heisenberg", L=40, periodic=False)
    long_word = "I"*19 + "XX" + "I"*19
    sparse = mpo_to_pauli(chain.mpo)
    print("Central XX coefficient:", coefficient(chain.mpo, long_word))
    print("Number of words:", sparse.n_strings())
    assert sparse.n_strings() == 3*(chain.L-1)
    """)
    md(r"""
    ## 2. Four independent mappings and four prepared states

    All examples have four sites. The local code specifies which Hilbert space is compared.

    | Model | Physical meaning of the code | Parameters |
    |---|---|---|
    | Lipkin | `0,1` represent `10,01` on a doublet | $\varepsilon=2,\ V=-1/3,\ W=-1/4$ |
    | Pairing | `0,1` represent `00,11` on a pair level | $\xi=g=1$ |
    | Heisenberg | `0,1` represent spin up and down | $J=1$, ring |
    | Hubbard | Site digits represent empty, down, up, double | $t=1,\ U=4$, ring |

    For Lipkin and pairing we compare both a direct compact mapping and the full Jordan–Wigner Hamiltonian projected onto the code. The projection acts on each **complete term**. For Hubbard we map the fermionic integrals directly. For Heisenberg we add the three exchange words per physical bond.
    """)
    code("""
    names = ("lipkin", "pairing", "heisenberg", "hubbard")
    print("model        qubits  words   max weight   operator ranks          CNOTs   error")
    for name in names:
        model = make_model(name)
        H = mpo_to_pauli(model.mpo)
        err = max_difference(H, mapped_pauli(model))
        if name in ("lipkin", "pairing"):
            err = max(err, max_difference(H, projected_jw(model)))
        print(f"{name:12} {H.n:5d} {H.n_strings():6d} {H.max_weight():9d}      "
              f"{str(operator_ranks(H)):23} {step_cost(H)[1]:5d}   {err:.1e}")
        assert err < 1e-12
    """)
    md(r"""
    We now test states from **actual variational sweeps**. Use the sequential isometries of Section 3.9 to prepare the retained MPS, then evaluate the Pauli sum on its simulated output. The two energies for the same state should agree. The difference from the independent ground energy measures something else.

    Try increasing the four bond caps to 3, 4, 4 and 16. Predict which error will change.
    """)
    code("""
    caps = dict(lipkin=2, pairing=2, heisenberg=2, hubbard=8)
    print("model         cap      E(MPO)     E(Pauli)    disagreement     E - E0")
    for name in names:
        model = make_model(name)
        result = solve(model, chi=caps[name])
        prepared, leakage = sequential(result.cores)
        E = mapped_pauli(model).expectation(prepared)
        E0, _ = exact(model)
        print(f"{name:12} {caps[name]:4} {result.energy:12.7f} {E.real:12.7f}"
              f"  {abs(E-result.energy):12.2e}    {E.real-E0:10.6f}")
        assert leakage < 1e-20 and abs(result.energy-E) < 1e-11
        np.testing.assert_allclose(prepared, to_vector(result.cores), atol=1e-11)
    """)
    md(r"""
    ## 3. An error invisible to occupation measurements

    In the original order orbital $2i$ is up at site $i$ and $2i+1$ is down there. The list $\pi$ gives the **old** label at each new position. When two adjacent occupied modes cross, their creation operators anticommute. Hence $F|xy\rangle=(-1)^{xy}|yx\rangle$. Compare `SWAP` with `SWAP CZ` on the ground state, keeping the spin-ordered Hamiltonian fixed.
    """)
    code("""
    E0, x = exact(hub)
    perm = spin_order(4)
    y = reorder_state(x, perm)
    z = reorder_state(x, perm, fermionic=False)
    Gspin = mapped_pauli(hub, "spin")
    print("New order:", perm)
    print("Left wire of each adjacent swap:", adjacent_swaps(perm))
    print("Largest probability difference:", np.max(abs(abs(y)**2-abs(z)**2)))
    print("Squared overlap:", abs(np.vdot(y, z))**2)
    print("Energy with signed and unsigned swaps:", Gspin.expectation(y).real, Gspin.expectation(z).real)
    assert max_difference(Gspin, reorder_pauli(Hsite, perm)) < 1e-12
    np.testing.assert_allclose(abs(y)**2, abs(z)**2, atol=1e-13)
    np.testing.assert_allclose(Gspin.apply(y), E0*y, atol=1e-12)
    """)
    md(r"""
    The ordinary swaps permute probabilities correctly and give the wrong coherences. On a single occupation determinant the sign would be an overall phase. The effect is visible here because hopping connects different determinants.

    ## 4. State rank and operator rank answer different questions

    Across a cut, reshape the state amplitudes into a matrix. The nonzero singular values give the Schmidt rank. For the Hamiltonian, form a matrix of Pauli coefficients indexed by the left and right words. Its rank gives the minimal exact MPO bond dimension at that qubit cut. A four-state Hubbard site comprises **two** qubits. The complete-site cuts of Chapter 3 are cuts 2, 4 and 6 in site order.

    Compare the spin order with a third order visiting spatial sites $0,2,1,3$ within each spin. Where is the largest rank? Does the middle cut determine it?
    """)
    code("""
    layouts = hubbard_orders()
    show(plot_ranks(layouts))
    print("order        state ranks                 operator ranks           worst tail at chi=4")
    for r in layouts:
        print(f"{r['layout']:11} {str(r['state_ranks']):27} {str(r['operator_ranks']):26} {r['max_tail4']:.8f}")
    for label, vector in [("site", x), ("spin", y)]:
        tails = [schmidt_weights(vector, 2, k)[4:].sum() for k in range(1,8)]
        print(f"{label}   middle tail = {tails[3]:.7f}   full MPS fidelity bound = {1-max(tails):.7f}")
    """)
    md(r"""
    ## 5. Compile a distant $ZZ$ rotation

    A real hopping bond contributes two words with contiguous support. In spin order both modes in a repulsion $Un_{i\uparrow}n_{i\downarrow}$ lie four wire intervals apart. How should we apply $e^{-i\theta Z_0Z_4}$ without changing the logical encoding?

    * **Route and return.** Move a qubit across the spectators with ordinary SWAPs. Undo the route after the adjacent rotation.
    * **Parity circuit.** Apply CNOTs from wire $j$ to $j+1$ in the order $3,2,1$, followed by $0,1,2,3$. The last wire then holds $x_0\oplus x_4$. Rotate it and reverse the two ladders.

    The check below tests every basis input, including all occupations of the spectator wires, and the phases of the resulting unitary.
    """)
    code("""
    show(plot_ladder())
    theta = 0.23
    expected = np.diag(np.exp(-1j*theta*string_matrix("ZIIIZ").diagonal()))
    for method in ("swap", "parity"):
        c = zz_rotation(5, 0, 4, theta, method)
        difference = np.linalg.norm(c.unitary()-expected)
        print(f"{method:7} CNOTs = {gate_counts(c)[1]:2d}   matrix error = {difference:.2g}")
        assert difference < 1e-11
    """)
    md(r"""
    **A controlled comparison of compiled circuits.** Start with a single physical sequence in site order. Conjugate every word by the same fermionic permutation. Both routed circuits omit the identity phase, so restore it explicitly before comparing state vectors. For a stricter test use a random complex state with no definite particle number. Counts exclude preparation, layout conversion and cancellations between successive rotations.
    """)
    code("""
    dt = 0.1
    rng = np.random.default_rng(418)
    sample = rng.normal(size=256) + 1j*rng.normal(size=256)
    sample /= np.linalg.norm(sample)
    ordered = grouped_hubbard(Hsite)
    out = gadget_step(ordered, sample, dt)
    print("order       direct    SWAP   parity   largest vector difference")
    for label, order in ORDERS.items():
        G = reorder_pauli(ordered, order)
        v = reorder_state(sample, order)
        target = reorder_state(out, order)
        phase = np.exp(-1j*dt*G.terms.get("I"*G.n, 0))
        counts, errors = [], []
        for method in ("swap", "parity"):
            c = line_step(G, dt, method)
            counts.append(gate_counts(c)[1])
            observed = phase*c.run(StateVector(8, v)).psi
            errors.append(np.linalg.norm(observed-target))
        print(f"{label:10} {step_cost(G)[1]:6d} {counts[0]:7d} {counts[1]:7d} {max(errors):19.2e}")
        assert max(errors) < 1e-11
    """)
    md(r"""
    ## 6. Exhaust all eight-orbital permutations

    For each cut, rearrangements within either half are local unitaries across that cut. They preserve both Schmidt spectra. This lets us tabulate only $2^8-2=254$ nonempty proper left subsets and reuse the results for all $8!$ orders. Gate counts come from the distances, with the preceding circuits as checks.

    The maximum discarded weight is a single-cut quantity evaluated on the exact state. It bounds the infidelity from below. The scan does not fit a new MPS in each order.
    """)
    code("""
    objective, other = "operator_rank", "logical"
    """)
    md(r"""
    **Predict before searching.** Choose two objectives in the cell above. Minimize the largest MPO rank (`operator_rank`), the direct CNOT count (`logical`) or the count on a line (`swap` or `parity`). From the preceding circuits, which order would you try first? Could an order attain both minima? Test the prediction on all the permutations.
    """)
    code("""
    rows = scan()
    a = minimizing_orders(rows, objective)
    b = minimizing_orders(rows, other)
    print(objective, len(a), other, len(b), "optimal for both", len(a & b))
    """)
    code("""
    minima = scan_summary(rows)
    print("metric          minimum      number of orders")
    winners = {}
    for item in minima:
        key, best = item["metric"], item["minimum"]
        winners[key] = minimizing_orders(rows, key)
        print(f"{key:15} {best:12.7g} {len(winners[key]):9d}")
    print("Minimize both ranks:", len(winners["operator_rank"] & winners["state_rank"]))
    for key in ("logical", "swap", "parity"):
        print("Minimize operator rank and", key, "CNOTs:", len(winners["operator_rank"] & winners[key]))
    assert len(rows) == 40320
    """)
    code("""
    counts = Counter((r["logical"], r["operator_rank"]) for r in rows)
    xs = sorted({p[0] for p in counts})
    ys = sorted({p[1] for p in counts})
    fig, ax = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
    for (cost, rank), number in sorted(counts.items()):
        ax.scatter(cost, rank, s=number/4, color="#397e91", alpha=.60, edgecolor="#163959")
    for r in layouts:
        cost, rank = r["logical"], max(r["operator_ranks"])
        ax.annotate(r["layout"], (cost, rank), xytext=(10, 8), textcoords="offset points",
                    fontsize=10, color="#9d3f20", weight="bold")
    ax.set(xlabel="Direct CNOTs per first-order step", ylabel="Largest operator rank",
           title="All four-site Hubbard orders · marker area counts permutations",
           xticks=xs, yticks=ys, xlim=(51, 141), ylim=(6.35, 14.8))
    ax.spines[["right","top"]].set_visible(False)
    show(fig)
    """)
    md(r"""
    The lowest occupied row and leftmost occupied column do not meet. The ordering with the smallest peak operator rank cannot minimize this direct gate count.

    **Change the design objective.** Choose a connectivity and an upper limit on the maximum operator rank. Which ordering would you take? Here ties are broken using the maximum state rank, the operator rank and finally the orbital list.
    """)
    code("""
    metric = "parity"              # try "logical" or "swap"
    max_rank = 7                   # try 8 and 10
    allowed = [r for r in rows if r["operator_rank"] <= max_rank]
    if allowed:
        choice = min(allowed, key=lambda r: (r[metric], r["state_rank"], r["operator_rank"], r["order"]))
        print("Selected order:", choice["order"], "  CNOTs:", choice[metric])
        print("State rank:", choice["state_rank"], "  Operator rank:", choice["operator_rank"])
    else:
        print("No encoding satisfies the proposed rank limit.")
    """)
    md(r"""
    ## 7. Does the circuit still implement the same approximation?

    Apply the diagonal terms first and then each $X$-ended hop immediately followed by its $Y$-ended partner, in order of their endpoints. Conjugating the **ordered product** by $F_\pi$ gives exactly the same approximation in another encoding. Sorting both lists of Pauli words independently can change the order of noncommuting factors.

    For the exact ground state $x$, the exact output is $e^{-iE_0\delta t}x$. Compare this with a first-order step. Then separate all $X$-ended rotations from their $Y$-ended partners and measure the probability of leaving the balanced four-particle sector.
    """)
    code("""
    G = reorder_pauli(ordered, perm)
    def mismatch(A, B, dt):
        return np.linalg.norm(reorder_state(gadget_step(A,x,dt),perm) - gadget_step(B,y,dt))

    print("dt       matched     sorted apart    step error    grouped leak    split leak")
    for dt in (0.1, 0.05, 0.025):
        u = gadget_step(ordered, x, dt)
        v = gadget_step(split_hubbard(ordered), x, dt)
        scores = [mismatch(ordered, G, dt),
                  mismatch(sorted_terms(ordered), sorted_terms(G), dt),
                  np.linalg.norm(u-np.exp(-1j*E0*dt)*x),
                  hubbard_leakage(u, range(8)), hubbard_leakage(v, range(8))]
        print(f"{dt:<6g}", " ".join(f"{a:13.5g}" for a in scores))
        assert scores[0] < 1e-11 and scores[3] < 1e-20
    """)
    md(r"""
    Halving the time step reduces the local vector error by about four and the leakage probability of the split sequence by about sixteen. Both sequences cost 104 CNOTs in site order with unrestricted connectivity.

    **Before moving to Chapter 4**

    1. Keep the spin order fixed and take another initial determinant. Which signs become global phases? Which signs remain visible after evolution?
    2. Use `make_model("hubbard", periodic=False)` for an open chain. Recompute the ranks and circuit counts directly. The exhaustive scan above is specifically for the four-site ring.
    3. Replace the exact eigenstate by a state with MPS cap eight. Why can you no longer use a single phase as the reference evolution?

    See Section 3.10 for the derivations, Section 3.9 for the DMRG and MPS preparation algorithms, and `BookPrograms/chapter3/validate_mpo.py` for the independent tests.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
