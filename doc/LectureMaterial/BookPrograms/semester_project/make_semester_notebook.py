"""Print one clean FYS5419/9419 semester notebook. Use a model name as argument."""
import argparse
from hashlib import sha256
from textwrap import dedent, indent

import nbformat as nb

TRACKS = {
    "pairing": dict(
        title="Pairing across the Fermi surface", symbol="g", score="Upper-half pair fraction",
        question="How many directions describe the redistribution of pairs as attraction grows?",
        summary=r"""
        Start with the four-level, two-pair check at $g=\xi=1$ in week 7.
        Then use eight equally spaced levels $p=0,\ldots,7$ with four pairs, no unpaired
        particles and $\xi=1$. The bit $b_p=1$ denotes an occupied pair level.
        The initial determinant is $|11110000\rangle$. The Hamiltonian is

        $$H=\sum_p 2p\,n_p-\frac{g}{2}\sum_{p,q}P_p^\dagger P_q.$$

        Here $P_p^\dagger$ creates a time-reversed pair and $n_p=P_p^\dagger P_p$.
        The diagonal terms $p=q$ give $-2g$ in this sector. Off-diagonal transfers
        have amplitude $-g/2$. There are $\binom{8}{4}=70$ strings.
        The first report uses $g=1$. Vary $g$ from $0.1$ to $3.1$ for the family.
        """,
        target=r"""
        The total number of pairs is fixed. Instead measure the fraction in the upper
        half, $y=\langle N_>\rangle/4$ with $N_>=\sum_{p=4}^7 n_p$. Perturb **each upper
        pair energy** by $\lambda$. Check $y=\partial_\lambda E_0/4$ at zero perturbation.
        Differentiating with respect to $g$ would probe a different observable.
        """,
        custom=r"""
        ### A constant that matters in spectroscopy

        Construct the action on the filled lower half. Each of the four occupied levels
        connects to each of the four empty ones. Removing the diagonal pairing term moves
        every energy in this sector. Predict what happens to $w_0$, the ground-state
        energy and the clock phase if the energy offset is left uncorrected.
        """,
        demo="""
        b = sector(name)
        j = np.flatnonzero(b == 0b11110000).item()
        col = h[:,j].copy()
        np.testing.assert_allclose(col[j], 2*(0+1+2+3)-2*anchor)
        col[j] = 0
        np.testing.assert_allclose(np.sort(col)[:16], -anchor/2)
        assert np.count_nonzero(col) == 16
        e, v = np.linalg.eigh(h + 2*anchor*np.eye(len(b)))
        print('Energy with p=q omitted', e[0], 'ground overlap', abs(v[:,0] @ psi[b])**2)
        """,
        own="Build a second sector matrix using occupied sets. Test a string with a hole below the Fermi surface and check its 16 transfers.",
        layer=r"""
        Use the 16 transfers $(p,q)$ with $p=0,\ldots,3$ and $q=4,\ldots,7$ in lexicographic
        order. Here $\eta=1$. The Hamiltonian and time evolution include **all 28** unordered
        level pairs. At the anchor measure the diagonal part in $Z$ and use all-$X$ and
        all-$Y$ settings for $-(X_iX_j+Y_iY_j)/4$ on every pair.
        """,
        follow="Pairing allows long-range transfers. Compare a single shared angle with independent angles for transfers of different level spacings. Include the cost of finding those angles.",
        challenge="At fixed D, plot the probability distribution of the number of pairs above the Fermi surface. Can two states have the same mean and different number fluctuations? Test whether successful decoding preserves the fluctuations.",
        count=55,
    ),
    "heisenberg": dict(
        title="The Heisenberg ring and exchange anisotropy", symbol="Δ", score="Antiparallel bond fraction",
        question="Can a good local correlation hide a poor approximation to the state of the ring?",
        summary=r"""
        Verify the isotropic four-spin antiferromagnetic ring first. Increase to eight
        sites with periodic boundaries, $S_i^\alpha=\sigma_i^\alpha/2$ and
        $|0\rangle=|\uparrow\rangle$. Four down spins select the $S_z=0$ sector
        with $\binom{8}{4}=70$ strings. The Néel product is $|01010101\rangle$.

        $$H=\sum_{i=0}^7(S_i^xS_{i+1}^x+S_i^yS_{i+1}^y+\Delta S_i^zS_{i+1}^z),
        \qquad S_8^\alpha=S_0^\alpha.$$

        The isotropic point $\Delta=1$ is the first report's reference. We vary
        $\Delta$ from $0.1$ to $3.1$ along the XXZ family. Multiplying the isotropic
        Hamiltonian by a positive scalar would leave its eigenvectors unchanged.
        """,
        target=r"""
        A complete string gives the fraction of **antiparallel bonds**, including the
        closing bond. Each parallel bond contributes $1/4$ to the derivative of $H$
        and each antiparallel bond contributes $-1/4$. Consequently
        $\partial_\Delta E_0=2-4y$. The total magnetization cannot distinguish these states.
        """,
        custom=r"""
        ### Global spin reversal and local order

        Reversing all spins preserves the sector. Let $F=X^{\otimes 8}$. Verify
        $FHF=H$ and compare $|\langle F\rangle|$ with the staggered magnetization.
        A nondegenerate ground state must be an eigenvector of $F$. A finite-bond
        approximation may favor one staggered configuration.
        """,
        demo="""
        b = sector(name)
        flip = np.searchsorted(b, 255-b)
        np.testing.assert_allclose(h[np.ix_(flip,flip)], h)
        staggered = (1-2*BITS) @ ((-1.)**np.arange(8)) / 8
        def symmetry(x):
            return abs(x @ x[::-1]), x**2 @ staggered, x**2 @ diagonal(name)
        print('                    |<F>|    staggered Z    antiparallel')
        for label, state in [('Néel', product(name)), ('exact', psi)]:
            print(f'{label:>15}', np.round(symmetry(state), 7))
        """,
        own="Verify the closing bond by constructing the exchange on sites 7 and 0. Test whether multiplying all couplings by two changes the exact ground-state projector.",
        layer=r"""
        Visit bonds $(i,i+1\bmod 8)$ in order, directing each transfer from the odd
        site to the even site so $\eta=1$. The isotropic bond is
        $(X_iX_j+Y_iY_j+Z_iZ_j)/4$. Measure every bond in the same setting using
        complete strings in the three global bases $Z,X,Y$.
        """,
        follow="At fixed cap, compare the local bond score, spin-reversal overlap and ground weight at strong anisotropy. Explain the role of the gap in relating energy and fidelity.",
        challenge="Train the encoder on the original states and on a family augmented with their globally reversed partners. Keep each pair in one split. Does the symmetry augmentation improve exact validation rejection or just the local score?",
        count=15,
    ),
    "hubbard": dict(
        title="Charge fluctuations in the Hubbard ring", symbol="U/t", score="Normalized doublon count",
        question="What can an encoder learn when the state preparation suppresses charge fluctuations?",
        summary=r"""
        Check the two-site, two-electron Hubbard dimer with a single bond. Then use four
        sites on a periodic ring with $t=1$, $N_\uparrow=N_\downarrow=2$. A site is
        represented by two occupation bits in the order $(\uparrow,\downarrow)$,
        with the four sites next to each other in the Chapter 3 ordering.
        There are $\binom{4}{2}^2=36$ determinants. The product is $|10\,01\,10\,01\rangle$.

        $$H=-t\sum_{i,\sigma}(c^\dagger_{i\sigma}c_{i+1,\sigma}
          +c^\dagger_{i+1,\sigma}c_{i\sigma})+U\sum_i n_{i\uparrow}n_{i\downarrow}.$$

        Use $U/t=4$ for the first report. Vary $U/t$ from $0.4$ to $12.4$. This avoids
        the degeneracy of the noninteracting ring. The Chapter 7 spin-major register
        requires a signed fermionic reordering to compare amplitudes with this register.
        """,
        target=r"""
        Let $N_d$ count doubly occupied sites. Our score $y=\langle N_d\rangle/2$ is the
        fraction of up fermions sharing a site with a down fermion, twice the usual
        double occupancy per site. At $t=1$, $\partial_U E_0=2y$. For out-of-sector strings
        that can arise after decoding we cap the score at one and report leakage separately.
        """,
        custom=r"""
        ### The sign of a hop across the boundary

        For a hop between orbitals $a$ and $b$ the matrix element is
        $-t(-1)^{N_{\rm between}}$. Inspect the hop of an up fermion between sites
        zero and three. The five intervening modes include down-spin occupations.
        Dropping the sign on this bond changes the model.
        """,
        demo="""
        b = sector(name)
        examples = {}
        for j, word in enumerate(b):
            if BITS[word,0] == 1 and BITS[word,6] == 0:
                final = word ^ (1 << 7) ^ (1 << 1)
                k = np.searchsorted(b, final)
                between = int(BITS[word,1:6].sum())
                np.testing.assert_allclose(h[k,j], -(-1.)**between)
                examples[between % 2] = f'{word:08b} to {final:08b}   between={between}   H={h[k,j]:+.0f}'
        print(*examples.values(), sep='\\n')
        assert len(examples) == 2
        """,
        own="Derive the two-site singlet block. Compare its lowest energy with the warm-up. Explain why a two-site periodic convention that counts the same bond twice changes the answer.",
        layer=r"""
        Visit ring bonds in site order, up spin then down spin. Direct each hop from
        the occupied to the empty orbital of the starting product and include
        $\eta=(-1)^{N_{\rm between}}$ for each string. Measure $U N_d$ in $Z$.
        For each disjoint bond matching, apply signed $\pi/4$ rotations on both spin
        channels and sum the rotated source occupations minus the destination occupations.
        The two matchings together measure the hopping. Their extra circuit cost matters.
        """,
        follow="Inspect the energy, residual variance and doublon count at D = 2. If the energy is stable, does hopping still connect the state to configurations outside the retained local basis?",
        challenge="Compare double occupancy and its fluctuations before and after decoding. Does a small error in double occupancy imply that spin correlations have survived? Test a nearest-neighbor spin correlation and report its uncertainty.",
        count=15,
    ),
}

def build(name):
    t = TRACKS[name]
    book = nb.v4.new_notebook(metadata={
        "kernelspec": dict(name="python3", display_name="Python 3", language="python"),
        "language_info": dict(name="python"),
    })

    def add(kind, text):
        text = dedent(text).strip()
        cell = kind(text)
        cell.id = sha256((name+text).encode()).hexdigest()[:12]
        book.cells.append(cell)

    def md(s):
        add(nb.v4.new_markdown_cell, s)

    def code(s):
        add(nb.v4.new_code_cell, s)

    md(f"""
    # {t['title']}

    **FYS5419/9419 · Semester project · {name.capitalize()}**

    **{t['question']}** We will use the same eight-qubit preparations twice.
    In the first report we compare their energies and usefulness for a quantum circuit.
    In the second we train a predictor for a measurement and a quantum autoencoder
    for the states. Both use the saved preparations from the first report.

    Start with the project handout. Run Sections 1–3, write your own checks, and
    keep your results. Section 4 can follow the first report. After a kernel restart,
    run the setup below and continue at Section 5. Stop before Section 7 to record
    your decisions. Keep the full extracted project together. No device access is needed.

    **Before running the calculation** predict which input will give the best final
    variational energy. Will that input also be the most economical way of estimating
    the observable? Save your reasoning in a new Markdown cell.
    """)
    code("""
    import os, sys
    from pathlib import Path
    from io import BytesIO
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ.setdefault(var, '1')
    import numpy as np
    import matplotlib.pyplot as plt
    from IPython.display import display, Image

    name = 'MODEL'
    symbol, ylabel = 'SYMBOL', 'SCORE'
    root = next((p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p/'BookPrograms/semester_project/run_semester.py').is_file()), None)
    if root is None:
        raise FileNotFoundError('Extract the entire project and launch Jupyter inside it.')
    sys.path.insert(0, str(root/'BookPrograms/semester_project'))
    from families import BITS, grid, labels, sector, diagonal, warmup
    from preparations import (ANCHOR, CAPS, SPLITS, product, reference, response_check,
                              check_loader, cut_losses)
    from circuits import energy_shots, spectral
    from learning import observable, load_plan, verify_training
    from run_semester import make_training, load_training, physics_stage, fit_stage, evaluate
    out = Path('semester_results') / name
    anchor = grid(name)[ANCHOR]
    colors = ['#194668', '#b74d21', '#048472', '#72479a', '#727a85']

    def show(fig):
        data = BytesIO()
        fig.savefig(data, format='png', dpi=140, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        display(Image(data=data.getvalue(), width=880))

    def table(rows, *keys):
        def display_value(x):
            return f'{x:.6g}' if isinstance(x, (float, np.floating)) else str(x)
        w = [max(len(k), *(len(display_value(row[k])) for row in rows)) for k in keys]
        print('  '.join(k.rjust(m) for k,m in zip(keys,w)))
        for row in rows:
            print('  '.join(display_value(row[k]).rjust(m) for k,m in zip(keys,w)))
    """.replace("MODEL",name).replace("SYMBOL",t["symbol"]).replace("SCORE",t["score"]))

    md("## 1. Check the Hamiltonian and observable\n\n" + dedent(t["summary"]).strip()
       + "\n\nWire zero is the leftmost bit. We use $\\hbar=1$. " + dedent(t["target"]).strip())
    code("""
    print('Small-system energy', warmup(name))
    h, e0, psi, gap = reference(name)
    print(symbol, '=', anchor, '   sector dimension', len(h))
    print('Ground energy', e0, '   first gap in the sector', gap)
    measured, response = response_check(name)
    print('String score', measured, '   energy derivative check', response)
    np.testing.assert_allclose(measured, response, atol=1.e-7, rtol=0.)
    """)
    md(t['custom'])
    code(t['demo'])
    md("**Your independent check.** " + t["own"] +
       " Vary the finite-difference step in `response_check`. Explain when the truncation error gives way to roundoff.")

    md(r"""
    ## 2. Prepare the training states

    Use the same 81 grid **indices** as the Lipkin project. We set aside an interval
    within the fitted range and a separate range above it. The label `gap` refers
    to omitted couplings. It has no relation to the excitation energy $E_1-E_0$.
    The parameter grid itself is public. Split by parameter and keep all
    measurements from one state together.
    """)
    code("""
    groups = [np.flatnonzero(labels()==p) for p in SPLITS]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(81))
    assert labels()[ANCHOR] == 'train'
    fig, ax = plt.subplots(figsize=(9,2.45), layout='constrained')
    for j, idx in enumerate(groups):
        ax.scatter(grid(name)[idx], np.repeat(j, len(idx)), s=26, color=colors[j])
    ax.axvspan(*grid(name)[[32,40]], color=colors[3], alpha=.09)
    ax.axvline(anchor, ls=':', color=colors[0], lw=1.2)
    ax.set(yticks=range(5), yticklabels=[f'{s} ({len(i)})' for s,i in zip(SPLITS,groups)],
           xlabel=symbol, ylim=(4.55,-.55), title='The dotted line marks the shared reference point')
    show(fig)
    """)
    md(r"""
    Use exact diagonalization as a control (file label `D=0`). The two-site DMRG
    sweeps optimize independently from a product state at each coupling. The total MPS
    bond cap is $D$. Measure energy excess, residual variance, and ground weight

    $$\delta E=\langle H\rangle-E_0,\qquad \sigma_H^2=\|(H-\langle H\rangle)x\|^2,
       \qquad w_0=|\langle\psi_0|x\rangle|^2.$$

    Expanding $x$ in energy eigenstates gives $\delta E\geq(E_1-E_0)(1-w_0)$.
    For a fixed symmetry sector, when is this bound informative? The stopping rule
    checks energy change below $10^{-11}$ or a maximum of 32 round trips.
    """)
    code("""
    train = make_training(name, out)
    i = train[0].at()
    rows = []
    for d, b in train.items():
        rows.append(dict(D=d, E=b.energy[i], excess=b.energy[i]-e0, variance=b.variance[i],
                         w0=b.fidelity[i], score=observable(name,b.states)[i],
                         max_sweeps=max(b.sweeps), stable=sum(b.converged)))
        assert np.all(b.energy-b.exact_energy >= b.gap*(1-b.fidelity)-1e-10)
    table(rows,*rows[0])
    print('The two sweep columns summarize the entire training group.')
    """)
    code("""
    fig, axes = plt.subplots(1,2,figsize=(9.25,3.35),layout='constrained')
    for j, d in enumerate(CAPS):
        b = train[d]
        axes[0].scatter(b.values, observable(name,b.states), color=colors[j],
                        label=f'D={d}' if d else 'exact', marker='o' if d else 'x',
                        s=22 if d else 38, zorder=7-j)
        if d and d < 16:
            axes[1].scatter(b.values, b.fidelity, color=colors[j], s=21, label=f'D={d}')
    axes[0].set(ylabel=ylabel, title='One observable')
    axes[1].set(ylabel='Ground-state weight', title='Overlap of full states')
    for ax in axes:
        ax.set(xlabel=symbol)
        ax.grid(alpha=.19)
        ax.legend(fontsize=8, ncol=3,loc='upper center', bbox_to_anchor=(.5,-.24))
    show(fig)
    """)
    if name == "heisenberg":
        code("""
        for d in CAPS:
            print(f'D={d:2d}   |<F>|, staggered Z, bond fraction', np.round(symmetry(train[d].states[i]),6))
        """)
    if name == "hubbard":
        code("""
        # Which subspace carries the residual of the D=2 state?
        b = sector(name)
        x = train[2].states[i][b]
        r = h @ x - train[2].energy[i]*x
        for count in (0,1,2):
            keep = diagonal(name)[b]*2 == count
            print(count, 'doublons   weight', round(x[keep]@x[keep],7),
                  '   residual squared', round(r[keep]@r[keep],7))
        """)
    if name == "pairing":
        code("""
        # A mean cannot tell us how many different pair numbers contribute.
        number = BITS[:,4:].sum(axis=1)
        for d in CAPS:
            probs = np.bincount(number, weights=train[d].states[i]**2, minlength=5)
            print(f'D={d:2d}   P(0), ..., P(4)', np.round(probs,7))
        """)
    md(r"""
    ### Entanglement and loading

    A cut through one normalized exact state gives probabilities $s_a^2$.
    Any rank-$D$ state at that cut loses at least $\sum_{a>D}s_a^2$ in squared
    overlap. DMRG imposes every cut constraint simultaneously. Use whole-site cuts
    (two bits per site for Hubbard) and compare with the ideal sequential MPS loader.
    """)
    code("""
    for d in CAPS[1:]:
        tail = cut_losses(name, psi, d)
        miss = max(0., 1-train[d].fidelity[i])
        assert miss >= max(tail)-1e-10
        print(f'D={d:2d}  largest single-cut tail {max(tail):.5g}  actual missing weight {miss:.5g}')
    print('D=4 loader infidelity and final bond leakage', check_loader(name,4))
    """)
    md("**Your investigation.** " + t["follow"])
    md(r"""
    ## 3. Change the input to the same variational circuit

    Compare the product, exact and four DMRG starts. On each directed bond leave
    $|00\rangle,|11\rangle$ fixed and use the ordered transfer

    $$|10\rangle\mapsto c|10\rangle+\eta s|01\rangle,\qquad
      |01\rangle\mapsto c|01\rangle-\eta s|10\rangle,$$

    with $c=\cos\theta$, $s=\sin\theta$. Orient each transfer using the product
    reference even when applying the circuit to a different state.
    """ + "\n" + indent(dedent(t["layer"]).strip(), "    ") + r"""

    Scan 161 common angles in $[-\pi/4,\pi/4]$ using ideal expectations.
    Verify the chosen angle with 1,000 fresh strings per setting. The
    reported standard error retains within-string correlations.
    """)
    code("""
    vqe, clock, filters, mesh = physics_stage(name, out)
    table(vqe, 'source','initial','angle','optimized','estimate','se','copies')
    assert all(row['optimized'] <= row['initial']+1.e-10 for row in vqe)
    """)
    md(r"""
    **Your noise check.** Repeat the following example with 100 independent seeds.
    Compare the observed scatter with the mean estimated standard error.
    Can you resolve the difference between two optimized states with this budget?
    Charge separately for a sampled grid search. The demonstration below uses a raw
    DMRG preparation.
    """)
    code("""
    for shots in (100,1000,10000):
        obs = energy_shots(name, train[4].states[i], shots=shots, seed=9419)
        print(f"{shots:5d} per basis   mean {obs['estimate']:.6f}   "
              f"sample SE {obs['se']:.5f}   expected SE {obs['expected_se']:.5f}")
    """)
    md(r"""
    **First report.** Include your independent matrix check, a cut analysis, an
    energy and uncertainty comparison, and a prediction for the learning tasks.
    Keep the five `train_D*.npz` files. The inputs for learning are the states
    **before** the variational layer.

    ## 4. A follow-up for dynamics and spectroscopy

    Quench the product state to the reference Hamiltonian and evolve to time one.
    Each symmetric step takes a diagonal half step, each transfer for a half step,
    the reverse sequence and another diagonal half step. Merging the central
    transfer gives COUNT logical transfer rotations per step. Diagonal phases,
    routing and decomposition into hardware gates are separate costs.
    """.replace("COUNT",str(t["count"])))
    code("""
    table(mesh, 'steps','pair_gates','exact','trotter','error','infidelity')
    for key in ('error','infidelity'):
        print(key, 'successive orders', np.round(-np.diff(np.log2([r[key] for r in mesh])),3))
    """)
    md(r"""
    QPE uses $U=\exp[-2\pi i(H+12I)/64]$. For $M=2^b$ relabel clock value $k$
    by $j=(-k)\bmod M$ and report $-12+64j/M$. Compare the nearest-bin probability,
    the probability of a hit within $0.01$ of $E_0$, and the ground weight conditional
    on observing the nearest bin. Explain a nonmonotonic result using bin locations.

    Independently, rodeo filtering takes a supplied target $E_0+\delta$. A component
    of energy $E$ acquires $(1+\exp[-i(E-E_0-\delta)t])/2$ per accepted cycle for
    $t=0.5,1,1.5,2$. With immediate restart and cumulative survival $P_j$, $P_0=1$,
    expected controlled time per accepted output is $\sum_j P_{j-1}|t_j|/P_4$.
    Both use exact evolution and fresh copies of the original inputs.
    """)
    code("""
    table([r for r in clock if r['source']=='D=4'],
          'bits','spacing','w0','nearest','hit','clock_fidelity','qpe_time')
    table([r for r in filters if r['detuning']==0 or r['source']=='D=4'],
          'source','detuning','survival','fidelity','attempts','rodeo_time')
    """)
    md(r"""
    ## 5. Reopen the states and learn the observable

    Restart the kernel and run only the setup cell before this section.
    Reuse the same `semester_results` folder. For a new protocol, change the folder first.

    For training labels use the exact ground-state value $y$. Inputs are the physical
    states $x_D$ at a fixed preparation cap. At inference match that cap. A direct
    measurement samples the same diagonal score on $x_D$ and can carry a preparation bias.
    """)
    code("""
    train = load_training(name, out)
    y = observable(name, train[0].states)
    print(name, '   state array for each preparation', train[0].states.shape)
    for d, source in train.items():
        err = observable(name, source.states)-y
        print(f'D={d:2d}   maximum absolute bias on training couplings {np.max(abs(err)):.6g}')
    """)
    md(r"""
    Compare a linear model on complete string probabilities $p_x$ with the fidelity kernel,

    $$k_p(x,z)=p_x^\mathsf{T}p_z,\qquad k_F(x,z)=|x^\dagger z|^2,\qquad
       (G+\lambda I)\alpha=y_{\rm train},\qquad G_{ij}=k(x_i,x_j).$$

    Fit without an intercept. Use exact training kernels and choose a separate ridge from
    $10^{-8},10^{-6},10^{-4},10^{-2},1$ by validation. For the fidelity kernel compare
    noiseless selection with selection accounting for measurement variance. Estimating
    every query overlap by $m$ independent all-zero tests after inverse preparation gives

    $$\mathrm{Var}(\hat y\mid\alpha)=\frac{1}{m}\sum_i\alpha_i^2 k_i(1-k_i).$$

    Compare direct measurement at the same $26m$ query preparations. One full string is
    one draw. Count inverse circuits, label acquisition and training separately. When the
    coupling is known, also interpolate the bracketing training labels linearly and extend
    the end secant for extrapolation. This baseline needs no query state.

    **Before fitting** record your proposed measurement budget and mean rejection threshold.
    The following defaults match the comparison in the handout.
    """)
    code("""
    m, tolerance = 1000, 1.e-3
    plan, validation, widths = fit_stage(name, out, tolerance=tolerance, per_pair=m)
    for d, fits in plan.kernels.items():
        print(f'D={d:2d}  chosen ridges', {key: fit.ridge for key,fit in fits.items()})
    table(validation, 'D','known_parameter','direct_shots','linear','ideal','ideal_shots','finite_shots')
    """)
    md(r"""
    `ideal` uses a ridge chosen with noiseless validation. `finite` uses one chosen
    with readout variance included. Columns ending in `_shots` give the square root of
    mean squared bias plus mean variance. Other columns exclude shot noise.
    Large regression coefficients can amplify independent shot fluctuations. Predictions
    are unbounded, so a large error need not indicate a probability outside $[0,1]$.

    **Your experiment.** Use the following simulation to check the conditional variance
    at a training input. Change the query and repeat at two more budgets. How many
    shots are needed for the validation advantage, if any, to survive?
    """)
    code("""
    query = train[4].states[[train[4].at()]]
    rng = np.random.default_rng(9419)
    for key in ('ideal','finite'):
        fit = plan.kernels[4][key]
        k = (abs(query.conj() @ fit.train.T)**2).ravel().clip(0,1)
        trials = (rng.binomial(m, k, size=(2000,len(k)))/m) @ fit.alpha
        print(f'{key:6}   coefficient norm {np.linalg.norm(fit.alpha):.4g}   '
              f'predicted SD {fit.fidelity_sd(query,m)[0]:.4g}   simulated SD {trials.std(ddof=1):.4g}')
    """)
    md(r"""
    ## 6. Compress the family with a quantum autoencoder

    Keep three dimensions separate. The bond cap $D$ limits the preparation of one
    state. The staircase width $W$ limits the intermediate directions as the Chapter 12
    encoder processes one qubit at a time. Its final dimension $K=2,4$ means one or
    two latent qubits. Use $W=16$ throughout selection. Compare with $W=8$ on the
    exact training ensemble to diagnose loss inside the staircase.

    Write $A_D=[x_1,\ldots,x_T]/\sqrt{T}$ without centering. The smallest mean rejection
    obtainable on these inputs by any rank-$K$ projector is $\sum_{a>K}s_a(A_D)^2$.
    For the learned accepted subspace $Q$, compute

    $$p=\|Q^\dagger x\|^2,\qquad \ell=1-p,\qquad
       x_{\rm dec}=QQ^\dagger x/\sqrt p\quad(p>0).$$

    After successful decoding test the observable and leakage into the wrong physical
    sector. Explain why the singular values of $A_D$ differ from those across one
    physical cut in Section 2.
    """)
    code("""
    print('Exact-source validation at two intermediate widths')
    table(widths,'width','K','rejection','leakage')
    print('Source bound and staircase rejection at width 16')
    table(plan.validation,'D','K','rank','source_bound','fit','exact_train','exact_validation')
    print('Frozen selection (D, K)', plan.selected)
    """)
    md(r"""
    First compare `fit` on each preparation with `exact_train` at identical couplings.
    Then compare exact training and exact validation scores. Which change measures
    preparation bias and which measures transfer to new inputs?

    Among positive caps with mean exact validation rejection at most $10^{-3}$,
    choose the smallest $K$, then the smallest $D$. Require at least $K$ source
    singular values above $10^{-10}$ so that an arbitrary completion of untrained
    directions cannot determine the choice. Other rows are diagnostic. If no pair
    qualifies, report that outcome. $D=16$ can represent the full state on these
    registers. It must still pass the numerical checks.

    **Pause before testing.** Record your choice, the ridges at $D=4$, which baseline
    you would use, and your predictions for the three groups. The actual fitted
    coefficients and accepted subspaces are saved along with `choices.json`.
    """)
    code("""
    frozen = load_plan(out)
    verify_training(frozen, train)
    print('Model', frozen.name, '   selected', frozen.selected, '   shots per pair', frozen.per_pair)
    """)
    md(r"""
    ## 7. Evaluate once on unseen couplings

    Use the saved decisions. The held-out groups test interpolation, the omitted
    interval and extrapolation separately. Do not tune the models using their scores.
    """)
    code("""
    regression, compression = evaluate(name, out)
    table(regression, 'split','D','known_parameter','direct_shots','linear','ideal','finite_shots')
    chosen = [r for r in compression if r['selected']]
    if chosen:
        table(chosen, 'split','D','K','rejection','worst','accepted_shift','accepted_leakage')
    else:
        print('No encoder passed validation. Keep that decision.')
    """)
    code("""
    fig, axes = plt.subplots(1,2,figsize=(9.4,3.65),layout='constrained')
    xs = np.arange(4)
    for j,(key,label) in enumerate([('direct_shots','Direct Z'),('finite_shots','Fidelity ridge'),
                                    ('known_parameter','Known parameter')]):
        ys = [r[key] for r in validation+regression if r['D']==4]
        axes[0].plot(xs, ys, marker=('o','s','^')[j], color=colors[j],label=label)
    axes[0].set(title='Predict the observable at D = 4', yscale='log', ylabel='Root expected squared error')
    k = plan.selected[1] if plan.selected else 2
    for j, d in enumerate((4,8,16)):
        val = next(r['exact_validation'] for r in plan.validation if (r['D'],r['K'])==(d,k))
        losses = [val]+[r['rejection'] for r in compression if (r['D'],r['K'])==(d,k)]
        axes[1].plot(xs,losses, marker=('s','o','x')[j],ls=('-','--',':')[j],color=colors[j], label=f'D={d}')
    axes[1].axhline(tolerance, color='#536170', ls='-.', label='Tolerance')
    axes[1].set(title=f'Exact inputs with K = {k}', yscale='log', ylabel='Mean rejection')
    for ax in axes:
        ax.set_xticks(xs, SPLITS[1:], rotation=22, ha='right')
        ax.grid(axis='y',alpha=.22)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8,loc='upper center', ncol=2, bbox_to_anchor=(.5,-.34))
    show(fig)
    """)
    md(r"""
    **Diagnostic comparison.** At fixed preparation, what does a second latent qubit buy?
    Examine both absolute rejection and the worst single case. If the training family has
    lower rank than the latent dimension, treat additional directions with care.
    """)
    code("""
    for d in (4,8,16):
        for split in SPLITS[2:]:
            loss = {r['K']:r['rejection'] for r in compression if (r['D'],r['split'])==(d,split)}
            print(f"D={d:2d} {split:>14}  one qubit {loss[2]:.6g}   two qubits {loss[4]:.6g}")
    """)
    md("**Model-specific extension.** " + t["challenge"] + "\n\n" + dedent(r"""
    **Second report.** Give a recommendation for a new coupling. Include your frozen decision,
    a direct measurement comparison, and one reason the conclusion might change if the
    exact targets became expensive. `accepted_shift` averages the absolute change after
    successful decoding, weighting each input equally. Derive the per-state bound
    $|\Delta y|\leq\sqrt{\ell}$ from pure-state trace distance. Can a small mean rejection
    guarantee a bound on every input?

    Keep separate accounts for classical sweeps, exact labels, circuit preparation,
    measurements, failed filters and postselection. This small simulation by itself
    cannot demonstrate a computational advantage.
    """).strip())
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(TRACKS))
    print(nb.writes(build(parser.parse_args().model)))
