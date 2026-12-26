"""Generate the Section 3.9 lab. Redirect stdout to dmrg_mps.ipynb."""
from hashlib import sha256
from textwrap import dedent

import nbformat as nbf


def build():
    nb = nbf.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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
    # Section 3.9 · DMRG and matrix product states

    **How many block states are worth keeping?** We will examine three tasks with different criteria for success.

    1. Compress a known ground state across one cut and then across a whole chain.
    2. Find a low-energy state with two-site density-matrix renormalization group (DMRG) sweeps, starting from a product state.
    3. Turn the matrix product state (MPS) into a sequence of unitary operations and check its preparation.

    Run the cells in order with a Python 3 kernel, NumPy and Matplotlib. Keep this notebook in the extracted book tree so it can import `BookPrograms/chapter3` and `BookPrograms/common`. No quantum SDK is needed. All figures are generated in memory.

    Site 0 is the leftmost tensor factor. A state tensor is indexed by (left, physical, right). A matrix product operator (MPO) tensor is indexed by (left, right, output, input). The cap $\chi$ counts individual states across **all** symmetry blocks of a bond.
    """)
    code("""
    from pathlib import Path
    from io import BytesIO
    import sys
    import numpy as np
    from IPython.display import Image, display

    here = Path.cwd().resolve()
    root = next((p for p in (here, *here.parents)
                 if (p / "BookPrograms/chapter3/dmrg.py").is_file()), None)
    if root is None:
        raise FileNotFoundError("Open the notebook from inside the unpacked book tree.")
    sys.path[:0] = [str(root / "BookPrograms" / sub) for sub in ("chapter3", "common")]
    from dmrg_models import make_model, exact, matrix, lipkin_even_basis
    from dmrg import solve, expectation
    from mps_tools import (schmidt_weights, from_vector, to_vector, right_canonical,
                           unitaries, sequential)
    from dmrg_examples import (CAPS, compare, chain_data, plot_chain, plot_sweep,
                               observable, spin_partition, sector_loss)
    import matplotlib.pyplot as plt

    def show(fig):
        with BytesIO() as buf:
            fig.savefig(buf, format="png", dpi=126, bbox_inches="tight")
            display(Image(data=buf.getvalue()))
        plt.close(fig)

    def fidelity(a, b):
        return float(abs(np.vdot(a, b))**2)

    print("Python", sys.version.split()[0], "  NumPy", np.__version__)
    """)
    md(r"""
    ## 1. A singlet made from two dimers

    Take the isotropic four-spin Heisenberg ring at $J=1$, $S^z=0$. A singlet on each dimer gives $E=-3/2$. Predict the probability that a measurement of the first dimer in the true ground state yields a singlet. Its bond correlation is $-1/2$, between the singlet value $-3/4$ and the triplet value $1/4$.

    Write the exact coefficients as $C_{(s_0s_1),(s_2s_3)}$. The left density matrix is $CC^\dagger$. Its eigenvalues equal the squares of the singular values of $C$.
    """)
    code("""
    ring = make_model("heisenberg")
    e0, psi = exact(ring)
    C = psi.reshape(4, 4)
    rho = C @ C.conj().T
    weights = schmidt_weights(psi, 2, 2)
    dimer = np.array([0., 1., -1., 0.]) / np.sqrt(2)
    product = np.kron(dimer, dimer)
    print("Energy of two singlets and exact energy:", round(product @ matrix(ring.mpo) @ product, 8), round(e0, 8))
    print("Density matrix of sites 0 and 1")
    print(np.round(rho, 5))
    print("Weights:", np.round(weights, 7))
    print("Two-singlet probability:", round(fidelity(product, psi), 8))
    np.testing.assert_allclose(weights, np.linalg.eigvalsh(rho)[::-1], atol=1e-13)
    np.testing.assert_allclose(weights, [3/4, 1/12, 1/12, 1/12], atol=1e-13)
    """)
    md(r"""
    The three equal weights belong to one spin triplet. At $\chi=2$ the best single-cut probability is $5/6$, but one would have to split that multiplet. The code conserves $S^z$. It does not impose full spin-rotation symmetry.

    ## 2. Four definitions of a site

    All four problems have four sites. The Hubbard site needs two qubits. Lipkin uses one physical pseudospin per degeneracy label, even though a smaller collective basis is available for the symmetric ground state.

    | Model | Local states | Chosen sector | Parameters |
    |---|---|---|---|
    | Lipkin | lower, upper | even upper-level occupation | $\varepsilon=2,\ V=-1/3,\ W=-1/4$ |
    | Pairing | empty, pair | two pairs, seniority zero | $\xi=g=1$ |
    | Heisenberg ring | up, down | two down spins | $J=1$ |
    | Hubbard ring | empty, down, up, double | $N_\uparrow=N_\downarrow=2$ | $t=1,\ U=4$ |

    For each exact state, print the ranks of **all** cuts and the tail of the middle cut. Try explaining the Lipkin rank by counting the symmetric states of two spins.
    """)
    code("""
    refs = {}
    print("model         E0           ranks         middle tail at chi=2")
    for name in CAPS:
        model = make_model(name)
        e0, psi = exact(model)
        refs[name] = (model, e0, psi)
        spectra = [schmidt_weights(psi, model.d, i) for i in range(1, model.L)]
        ranks = [int(np.sum(w > 1e-13)) for w in spectra]
        print(f"{name:11} {e0:12.8f}    {str(ranks):14} {sum(spectra[1][2:]):.9f}")
        np.testing.assert_allclose(matrix(model.mpo) @ psi, e0 * psi, atol=2e-12)
        assert sector_loss(model, psi) < 1e-20
    """)
    md(r"""
    ### A change of cut in the Hubbard problem

    Group all up orbitals before all down orbitals. Every exchange of two occupied fermion modes contributes a minus sign. A plain transpose of the qubit axes would miss these signs. The two partitions below each put four modes on each side, but only the second fixes both particle counts on the respective sides. Does one central spectrum tell us the cost of simulating the entire chain?
    """)
    code("""
    hub, _, ground = refs["hubbard"]
    alternate = spin_partition(ground, hub.L)
    for label, x, d, cut in [("site | site", ground, 4, 2), ("up | down", alternate, 2, 4)]:
        w = schmidt_weights(x, d, cut)
        print(f"{label:12} rank {sum(w > 1e-13):2d}   tail at chi=4: {sum(w[4:]):.9f}")
    # Check the closing bond of the ring. Only interior occupations change.
    H = matrix(hub.mpo)
    for middle in [(1, 0), (1, 2)]:
        src = np.ravel_multi_index((0, *middle, 2), (4,)*4)
        dst = np.ravel_multi_index((2, *middle, 0), (4,)*4)
        n_between = sum(s != 0 for s in middle)   # both examples use singly occupied sites
        print("interior digits", middle, "  hopping matrix element", H[dst, src])
        assert H[dst, src] == -hub.couplings["t"] * (-1)**n_between
    """)
    md(r"""
    ## 3. Find the state without using the exact vector

    The exterior tensors supply orthonormal block bases. The local eigensolver varies $\Theta_{astb}$, using the two central MPO tensors and the environments. Reshape the solution to rows $(a,s)$ and columns $(t,b)$, split by charge, and keep the largest $\chi$ singular values overall. Their squares are probabilities **before** renormalization. One sweep means a full round trip.
    """)
    code("""
    show(plot_sweep())
    cap = 2                      # try 1, 3 and 4
    pairing = make_model("pairing")
    run = solve(pairing, cap)
    print("Product start:", pairing.start)
    for k, (energy, loss) in enumerate(zip(run.energies, run.discarded), 1):
        print(f"Sweep {k}   E = {energy:.10f}   largest local tail = {loss:.6g}")
    print("Retained tensor shapes:", [a.shape for a in run.cores])
    print("Charges at middle bond:", run.bonds[2].ravel())
    np.testing.assert_allclose(expectation(run.cores, pairing.mpo), run.energy, atol=1e-12)
    """)
    md(r"""
    ### Compare two objectives

    Now use the known state to check the result. For four binary sites and $\chi=2$, the middle is the only cut where we can lose weight. Is the state with the largest overlap also the one with the lowest energy? The spectral expression $E-E_0=\sum_{n>0}|c_n|^2(E_n-E_0)$ explains the difference.
    """)
    code("""
    e0, ref = exact(pairing)
    compressed, losses = from_vector(ref, 2, cap)
    print("method             energy       E-E0           F")
    for label, cores in [("SVD pass", compressed), ("DMRG", run.cores)]:
        E = expectation(cores, pairing.mpo)
        F = fidelity(ref, to_vector(cores))
        print(f"{label:12} {E:14.9f} {E-e0:12.6g} {F:12.9f}")
    np.testing.assert_allclose(1-fidelity(ref, to_vector(compressed)), sum(losses), atol=1e-12)
    """)
    md(r"""
    ### Change the interaction strength

    Leave the level spacing at $\xi=1$ and vary $g$. At $g=0$ the product start is exact. Watch how soon the numerical rank and the magnitude of the discarded weight begin to tell different stories. Can one MPS cap satisfy a target energy error over the whole interval?
    """)
    code("""
    strengths = [0., 0.1, 0.5, 1., 1.5, 2., 3.]
    print("g      rank   middle tail     energy error     1 - F")
    for g in strengths:
        model = make_model("pairing", g=g)
        trial = solve(model, chi=2)
        E, x = exact(model)
        w = schmidt_weights(x, 2, 2)
        print(f"{g:3.1f} {sum(w>1e-13):6d} {sum(w[2:]):14.6g} {trial.energy-E:15.6g}"
              f" {1-fidelity(x, to_vector(trial.cores)):12.6g}")
    """)
    md(r"""
    ## 4. Compare energies, overlaps, variances and observables

    Each cap starts independently from the same product state for its model. The exact solution enters only in scoring. We also check one observable per model.

    * Lipkin uses $2\langle J_z\rangle/L$.
    * Pairing uses the mean transfer $\sum_{p\ne q}\langle b^\dagger_p b_q\rangle/[L(L-1)]$.
    * Heisenberg uses the single bond $\langle\mathbf S_0\cdot\mathbf S_1\rangle$. Truncation can break translation symmetry.
    * Hubbard uses the mean double occupation $\sum_i\langle n_{i\uparrow}n_{i\downarrow}\rangle/L$.

    The variance is the squared norm of $(H-E)|\psi\rangle$. It vanishes for every eigenstate, including excited ones. The largest tail in the last sweep is a local diagnostic. It need not coincide with the infidelity.
    """)
    code("""
    rows = []
    for name in CAPS:
        part = compare(name)
        rows.extend(part)
        print(f"\\n{name}    exact observable = {part[0]['exact_observable']:.7f}")
        print("chi       E-E0           F     variance   observable    max tail")
        for r in part:
            print(f"{r['chi']:3d} {r['error']:11.4g} {r['fidelity']:11.7f} "
                  f"{r['variance']:11.4g} {r['observable']:12.7f} {r['last_max_loss']:11.4g}")
        assert abs(part[-1]["error"]) < 1e-10 and abs(1-part[-1]["fidelity"]) < 1e-10
    print("\\nMaximum weight outside the requested sector:", max(r["sector_loss"] for r in rows))
    """)
    md(r"""
    **Which Lipkin symmetry did we conserve?** There are eight even bit strings. Only three independent even states have $J=2$. Each column of $D$ gives equal amplitude to strings with a fixed number of promotions. Compare the odd probability with the weight outside the three columns. Which gap should enter the fidelity bound?
    """)
    code("""
    lip, _, _ = refs["lipkin"]
    D = lipkin_even_basis(lip.L)
    even = np.any(D != 0, axis=1)
    print("Even dimension, symmetric even dimension:", even.sum(), D.shape[1])
    H = matrix(lip.mpo)
    for block in (H[np.ix_(even, even)], D.T @ H @ D):
        levels = np.linalg.eigvalsh(block)
        print(f"Dimension {len(levels)}: gap {levels[1] - levels[0]:.8f}")
    for chi in (2, 3):
        x = to_vector(solve(lip, chi).cores)
        odd = sector_loss(lip, x)
        leakage = np.linalg.norm(x - D @ (D.T @ x))**2
        print(f"chi={chi}: odd={odd:.3g}, outside symmetric even space={leakage:.6g}")
        assert odd < 1e-20
        assert np.isclose(leakage, 8.627925e-6 if chi == 2 else 0., atol=1e-12)
    """)
    md(r"""
    The two gaps agree for these couplings. Use the full even block when parity is the only symmetry guaranteed by the truncation. At $\chi=2$ even a small component outside $J=2$ matters to the argument.

    **Why does the Hubbard energy stop changing?** Before raising the cap, examine the retained $(N_\uparrow,N_\downarrow)$ labels. Subtract the total particle counts on successive bonds. Which local occupations survive? Can a hop connect two retained configurations? Check your prediction against double occupation and energy variance.
    """)
    code("""
    stalled = solve(hub, 2)
    for i, q in enumerate(stalled.bonds):
        print(f"Prefix {i}: labels {q.tolist()}, totals {q.sum(axis=1).tolist()}")
    x = to_vector(stalled.cores)
    variance = np.linalg.norm(matrix(hub.mpo) @ x - stalled.energy*x)**2
    print("E, double occupation, variance:", stalled.energy, observable(hub, x), variance)
    print("Exact double occupation:", observable(hub, refs["hubbard"][2]))
    """)
    md(r"""
    If all totals at cut $i$ equal $i$, each site has one particle. Neither repulsion nor hopping contributes to the mean. A hop can still create a hole and a doubly occupied site, giving nonzero variance. Ties at a Schmidt cutoff can make small-cap results sensitive to numerical choices.

    **Test a different initial state.** Keep both particle counts fixed. A digit 3 represents a doubly occupied site. Compare the energies at larger caps before inferring anything from agreement of two last sweeps.
    """)
    code("""
    for start in ([2, 1, 2, 1], [3, 0, 3, 0]):
        for chi in (2, 4, 8, 16):
            trial = solve(hub, chi, start=start)
            x = to_vector(trial.cores)
            print(start, f"chi={chi:2d}   E={trial.energy:11.7f}   D={observable(hub,x):.6f}"
                         f"   energy stable={trial.converged}")
            assert sector_loss(hub, x) < 1e-20
    """)
    md(r"""
    ## 5. Which cut limits the accuracy?

    Appendix B gives the central Schmidt spectrum of the open twelve-spin Heisenberg chain. The left panel tests each cut on the **same exact vector**. The right panel uses only local eigenproblems during the sweeps. In the separate successive SVD pass we carry an unnormalized remainder from left to right. Discarded pieces from that pass are mutually orthogonal, so their squared norms sum to the final infidelity.
    """)
    code("""
    cuts, sweeps = chain_data()
    show(plot_chain(cuts, sweeps))
    for chi in (4, 8, 16):
        part = [r for r in cuts if r["chi"] == chi]
        last = [r for r in sweeps if r["chi"] == chi][-1]
        worst = max(r["exact_tail"] for r in part)
        svd_loss = sum(r["svd_loss"] for r in part)
        print(f"chi={chi:2d}   lower bound on 1-F: {worst:.7g}   sum of SVD losses: {svd_loss:.7g}")
        assert 1-last["final_fidelity"] >= worst-1e-11
        np.testing.assert_allclose(svd_loss, 1-last["svd_fidelity"], atol=1e-12)
    """)
    md(r"""
    ### A calculation beyond the full vector

    Forty spins would require $2^{40}$ amplitudes in the full computational basis. Keep the state as an MPS throughout this cell. The reported storage counts tensor entries only, excluding the environments and local eigensolver. Compare caps and changes between sweeps. Without an independent reference, an energy change is not an absolute error estimate.
    """)
    code("""
    large = make_model("heisenberg", L=40, periodic=False)
    print("Full vector entries:", f"{2**large.L:,}")
    for chi in (4, 8, 16):       # omit 16 for a quicker run
        trial = solve(large, chi, sweeps=6, tol=0)
        delta = abs(trial.energies[-1] - trial.energies[-2])
        print(f"chi={chi}   E={trial.energy:.9f}   last change={delta:.3g}"
              f"   MPS entries={sum(a.size for a in trial.cores):,}")
        assert trial.energy < -(large.L-1)/4     # the alternating product is a trial state
    """)
    md(r"""
    At $\chi=8$ the last two energies agree to about nine decimal places. Increasing the cap to sixteen changes the energy by about 0.0034. Which test is more informative about the digits worth reporting?

    ## 6. Prepare a chosen MPS coherently

    Right-canonical tensors define isometries
    $$U_i|0\rangle_i|a\rangle_{\rm bond}=\sum_{s,b}(A_i^s)_{ab}|s\rangle_i|b\rangle_{\rm bond}.$$
    The site precedes the bond register in every gate. Complete the specified columns by QR. Keep each emitted site and pass the same bond register on to the next gate. The last bond has dimension one, so the register must return to zero.

    Check three errors separately. Is the matrix unitary? Does the circuit prepare the intended MPS and release its bond register? How close is that MPS to the true ground state? The first two checks can pass even when the third fails.
    """)
    code("""
    print("model       chi   site + bond qubits    unitarity    vector error   leakage      F")
    for name, chi in [("lipkin", 3), ("pairing", 2), ("heisenberg", 2), ("hubbard", 16)]:
        model, E, ground = refs[name]
        cores = solve(model, chi).cores
        gates = unitaries(cores)
        D = len(gates[0]) // model.d
        for A, U in zip(right_canonical(cores), gates):
            a, d, b = A.shape
            prescribed = U[:, :a].reshape(d, D, a)[:, :b, :].transpose(2, 0, 1)
            np.testing.assert_allclose(prescribed, A, atol=2e-12)
        defect = max(np.linalg.norm(u.conj().T @ u - np.eye(len(u))) for u in gates)
        prepared, leak = sequential(cores)
        err = np.linalg.norm(prepared - to_vector(cores))
        F = fidelity(prepared, ground)
        nq = model.L * int(np.log2(model.d))
        print(f"{name:11} {chi:3d}        {nq} + {int(np.log2(D))}           {defect:.2e}"
              f"      {err:.2e}     {leak:.1e}   {F:.6f}")
        assert defect < 1e-11 and err < 1e-11 and leak < 1e-20
    """)
    md(r"""
    For pairing at $\chi=2$, ideal energy measurement samples the ground state with probability about 0.9981, yet the mean is high by about 0.0139. Chapter 7 asks whether an energy **report** is within 0.01 with probability at least 0.95. Resolution and the estimator matter. A count of dense unitaries here is not a count of native gates. These simulations do not include synthesis, routing, noise or the cost of repeating preparation.

    ## 7. What does a quantum autoencoder keep?

    For the comparison in Chapter 12, change the Lipkin problem to **eight** doublets, $\varepsilon=1$, $W=0$ and $V=-1.2/7$. Chapter 12 uses $\chi$ for the coupling, so write the number of retained states as $D$. Separate four qubits from the other four. How well can an encoder acting on just the first block retain this state with one or two latent qubits?

    The probability of measuring zeros on all discarded qubits equals the retained weight of the block projector. With an unrestricted encoder the best possible value is the sum of the $D$ largest eigenvalues of the reduced density matrix. Compare this single cut with an SVD pass over all cuts and an energy minimization by two-site sweeps.
    """)
    code("""
    from dmrg_examples import lipkin_block

    large = make_model("lipkin", L=8, eps=1, W=0, V=-1.2/7)
    _, psi = exact(large)
    C = psi.reshape(16, 16)
    weights = np.linalg.eigvalsh(C @ C.conj().T)[::-1]
    print("D    best trash cost   SVD pass loss     DMRG loss      DMRG E - E0")
    for r in lipkin_block():
        D = r["D"]
        np.testing.assert_allclose(r["success"], weights[:D].sum(), atol=1e-12)
        print(f"{D}    {r['tail']:14.6g} {r['svd_loss']:14.6g}"
              f" {r['dmrg_loss']:13.6g} {r['energy_error']:14.6g}")
    """)
    md(r"""
    For $D=2$, why is the loss at one cut smaller than the loss after the full SVD pass? For $D=4$ the two losses agree here. Use permutation symmetry to bound the rank of a block of three doublets. Then compare the optimal single-cut costs with the **trained** costs in the block experiment of Chapter 12. What restrictions might prevent an encoder from reaching the optimum?

    **Further investigations**

    1. Change the twelve-spin chain to open and periodic boundaries at fixed length. Compare the full sequence of cut spectra.
    2. For the four-level pairing problem, find the smallest tested cap that meets a 0.01 expectation-value tolerance at each coupling.
    3. Repeat the preparation check for the open twelve-spin chain at $\chi=8$. How many qubits must remain coherent if the output is used for phase estimation?

    For the derivations and bibliographic references, see Section 3.9 of Chapter 3 and the Schmidt decomposition in Appendix B. The numerical regression suite is `BookPrograms/chapter3/validate_dmrg.py`.
    """)
    nbf.validate(nb)
    return nb


if __name__ == "__main__":
    print(nbf.writes(build()))
