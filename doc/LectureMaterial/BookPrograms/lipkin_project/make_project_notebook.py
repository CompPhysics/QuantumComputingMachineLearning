"""Generate the clean project notebook on stdout. No simulation on import."""
from hashlib import sha256
from textwrap import dedent
import nbformat as nb


def build():
    book = nb.v4.new_notebook(metadata={
        "kernelspec": dict(name="python3", display_name="Python 3", language="python"),
        "language_info": dict(name="python"),
    })

    def add(kind, text):
        text = dedent(text).strip()
        cell = kind(text)
        cell.id = sha256(text.encode()).hexdigest()[:12]
        book.cells.append(cell)

    def md(s):
        add(nb.v4.new_markdown_cell, s)

    def code(s):
        add(nb.v4.new_code_cell, s)

    md(r"""
    # One Lipkin model across FYS5419/9419

    **Can a state that gives a poor energy still be useful for learning?**

    In the first project we prepare the same eight-spin system several ways. In the second we
    open the saved states and ask two different questions. Can we predict a measurable population?
    Can we keep the state of the system in one or two latent qubits?

    **Working method.** Start with the companion handout. For the first report work through the VQE experiment in Section 3.
    The dynamics and spectroscopy cells can wait until after the first report.
    Record your predictions and implement the independent checks in new cells. Restart the kernel
    for Section 4 and rerun only the setup below. Stop before Section 6 until your decisions are
    recorded. The reference calculations are supplied. The explanations, checks and extension are yours.

    This is a small, classical simulation. Use a Python kernel in the extracted project or course
    directory, keeping `BookPrograms` and `Notebooks` together. The calculations write to
    `lipkin_results` under the kernel's working directory. Reuse that folder after restarting.
    Choose a new name for a different experiment.
    """)
    code("""
    from pathlib import Path
    from io import BytesIO
    import sys
    import numpy as np
    import matplotlib.pyplot as plt
    from IPython.display import Image, display

    root = next((p for p in (Path.cwd(), *Path.cwd().parents)
                 if (p / 'BookPrograms/lipkin_project/project_states.py').is_file()), None)
    if root is None:
        raise FileNotFoundError('Extract the full project and start Jupyter inside it.')
    sys.path.insert(0, str(root / 'BookPrograms/lipkin_project'))
    from project_states import (ANCHOR, SPLITS, BASIS, UP, LipkinFamily, check_conventions,
                                check_loader, energy_shots, schmidt_weights)
    from project_kernels import occupation
    from run_project import make_training, load_training, physics, fit_stage, load_plan, evaluate

    out = Path('lipkin_results')
    palette = ['#126781', '#b45316', '#14816e', '#694997', '#526478']
    def show(fig):
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=135, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        display(Image(data=buf.getvalue(), width=880))

    def report(rows, *keys):
        def fmt(v):
            return f'{v:.6g}' if isinstance(v, (float, np.floating)) else str(v)
        widths = [max(len(k), *(len(fmt(r[k])) for r in rows)) for k in keys]
        print('  '.join(k.rjust(w) for k, w in zip(keys, widths)))
        for r in rows:
            print('  '.join(fmt(r[k]).rjust(w) for k, w in zip(keys, widths)))
    """)
    md(r"""
    ## 1. From the small VQE examples to the common family

    First recover the two week 6 checks with $\epsilon=2$, $V=-1/3$, $W=-1/4$.
    **Now change parameters.** For the rest of the project use $N=8$, $\epsilon=1$, $W=0$,
    $V=-\chi/7$. Wire zero is leftmost, $|0\rangle$ is the lower level and $\hbar=1$.

    $$H=J_z-\frac{\chi}{14}(J_+^2+J_-^2)
       =-\frac12\sum_i Z_i-\frac{\chi}{14}\sum_{i<j}(X_iX_j-Y_iY_j).$$

    A pair flip changes the number promoted $n=J_z+4$ by two. In the symmetric even
    sector $J=4$ the basis consists of five Dicke states with $n=0,2,4,6,8$.
    Column $n/2$ of $B$ is the equal superposition of strings with $n$ ones.
    The check $HB=Bh$ connects the physical MPO to the five-dimensional matrix $h$.
    In the full even sector there are 128 strings. Keep them all when auditing an approximate state.
    """)
    code("""
    warmup, h = check_conventions()
    print('Week 6 energies, N = 2 and 4', np.round(warmup, 9))
    print('Even J = 4 block for chi =', ANCHOR)
    print(h.round(5))
    print('Ground energy', np.linalg.eigvalsh(h)[0])
    # Independent ladder-operator check on the first link.
    assert np.isclose(h[1, 0], -ANCHOR * np.sqrt(8*7*2) / 14)
    """)
    md(r"""
    **Your check.** Derive all four links of $h$ from the ladder rule and construct the matrix
    without calling the book Hamiltonian. Test both $\chi=0$ and the training point $\chi=1.44$.
    Why would checking $B^\dagger HB=h$ alone be insufficient?

    Use the split from Chapter 12 throughout. The interval around the mean-field transition
    is omitted deliberately. Finite $N$ gives a smooth crossover. Never divide repeated
    measurements of a coupling between training and testing.
    """)
    code("""
    family = LipkinFamily()
    groups = [family.index(s) for s in SPLITS]
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(81))
    fig, ax = plt.subplots(figsize=(9, 2.4), layout='constrained')
    for j, (name, idx) in enumerate(zip(SPLITS, groups)):
        ax.scatter(family.chi[idx], [j]*len(idx), color=palette[j], s=25)
    ax.set(yticks=range(5), yticklabels=[f'{s} ({len(i)})' for s,i in zip(SPLITS,groups)],
           xlabel='Coupling χ', xlim=(-.045, 2.445), ylim=(4.55, -.55))
    ax.axvspan(.96, 1.20, color=palette[3], alpha=.09)
    ax.grid(axis='x', alpha=.22)
    show(fig)
    """)
    md(r"""
    ## 2. What does the bond dimension buy us?

    The Chapter 3 two-site DMRG solver optimizes in the physical even-parity chain.
    $D$ caps the bond dimension. The file label `D=0` denotes the exact control.
    A sweep can stop changing the energy even when the residual is large.
    For each normalized $x$ measure

    $$\Delta E=x^\dagger Hx-E_0,\quad
      \sigma_H^2=\|(H-E)x\|^2,\quad
      w_0=|\langle\psi_0|x\rangle|^2,\quad
      L=1-\|B^\dagger x\|^2.$$

    Predict which of these will respond most to increasing $D$. The saved vectors
    are the direct preparations, before any variational circuit or filter.
    """)
    code("""
    train = make_training(out)
    i = train[0].at()
    stats = []
    for d, b in train.items():
        stats.append(dict(D=d, E=b.energy[i], excess=b.energy[i]-b.exact_energy[i],
                          variance=b.variance[i], w0=b.fidelity[i], leakage=b.leakage[i],
                          max_sweeps=max(b.sweeps), stable=sum(b.converged)))
    report(stats, *stats[0])
    print('Ideal sequential loader at D=2, infidelity and residual bond probability')
    print(check_loader(2))
    """)
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout='constrained')
    for j, d in enumerate((2, 4)):
        b = train[d]
        for ax, y in zip(axes, (b.energy-b.exact_energy, 1-b.fidelity)):
            keep = y > 1e-13
            ax.scatter(b.chi[keep], y[keep], s=23, color=palette[j], label=f'D = {d}')
    for ax, label in zip(axes, ('Excess energy', 'Missing ground-state weight')):
        ax.set(xlabel='Training coupling χ', ylabel=label, yscale='log')
        ax.grid(alpha=.22)
        ax.legend()
    show(fig)
    """)
    md(r"""
    Values below the plotting scale ($10^{-13}$) are omitted. At the central cut the
    squared singular values sum to one. Their tail after $D$ is the minimum lost
    weight for **that cut of one state**. A DMRG state must meet constraints at all cuts.
    """)
    code("""
    weights = schmidt_weights(train[0].states[i], 2, 4)
    print('Central cut, non-negligible weights', weights[weights > 1e-12])
    for d in (2, 4):
        tail = weights[d:].sum()
        miss = 1-train[d].fidelity[i]
        print(f'D={d}  single-cut tail {tail:.8g}  actual missing weight {miss:.8g}')
        assert miss >= tail - 1e-11
    """)
    md(r"""
    **Your check.** Plot the loss across all seven cuts. Does the largest cut loss explain
    the entire infidelity? Compare it to $L$. Explain which restriction enforces parity
    and which would enforce permutation symmetry.

    ## 3. Use the same inputs for different physical tasks

    **VQE.** Apply one ordered layer of $\exp[-i\theta(X_iY_j+Y_iX_j)/2]$ on all
    $i<j$ in lexicographic order. Search 161 angles from $-0.2$ to $0.2$, including zero.
    All costs used in the search are ideal. Verify each optimum once using 1,000 fresh
    strings in each of the three settings $Z,X,Y$. Each string produces a single
    score for its setting. For outcomes $a_i=\pm1$ use
    $\sum_{i<j}a_i a_j=[(\sum_i a_i)^2-8]/2$. This retains correlations between pairs.
    """)
    code("""
    vqe, clock, filt, quench = physics(out, train)
    report(vqe, 'source','initial','angle','optimized','estimate','se','copies')
    print('Search evaluations per input', vqe[0]['evaluations'])
    """)
    md(r"""
    **Your experiment.** Explain any reversal in the ordering of the initial and final
    energies. Estimate the number of preparations for a fully sampled search. Then use
    100 independent seeds below to estimate the standard deviation of the energy and
    compare it with the reported standard error. Can a sample mean violate the variational bound?
    """)
    code("""
    x = train[2].states[i]
    for shots in (100, 1000, 10000):
        obs = energy_shots(x, shots=shots, seed=9419)
        print(f"{shots:5d} per basis   E = {obs['estimate']:.6f}   "
              f"SE = {obs['se']:.5f}   predicted SE = {obs['expected_se']:.5f}")
    """)
    md(r"""
    **Dynamics.** Quench the all-lower product state to $\chi=1.44$ and evolve to $t=1$.
    Each symmetric step applies a half step of $J_z$, the 28 pair half steps, then the
    reverse sequence. Merge the central pair. The counts refer to logical pair rotations.
    The evolution uses no MPS truncation. Compare the order of the population error with
    that of the infidelity.
    """)
    code("""
    report(quench, 'steps','pair_gates','exact','trotter','error','infidelity')
    for field in ('error', 'infidelity'):
        err = [r[field] for r in quench]
        print(field, 'successive orders', np.round(-np.diff(np.log2(err)), 3))
    """)
    md(r"""
    **Spectroscopy.** Start again with fresh copies of the *original* preparations.
    For QPE use $U=\exp[-2\pi i(H+16I)/32]$. With $M=2^b$, relabel clock value $k$ by
    $j=(-k)\bmod M$ and report $-16+32j/M$. The nearest bin and the union of bins
    within $0.01$ of $E_0$ are distinct events. `clock_fidelity` conditions on the nearest bin.

    The separate rodeo calculation is given a target $E_*=E_0+\delta$. An eigencomponent
    of energy $E$ acquires a factor $(1+e^{-i(E-E_*)t})/2$ per accepted cycle.
    For times $(0.5,1,1.5,2)$ let $P_j$ be cumulative survival, $P_0=1$.
    Immediate restart gives $1/P_4$ preparations and $\sum_{j=1}^4 P_{j-1}|t_j|/P_4$
    controlled time per accepted copy. Both calculations use the exact spectrum.
    """)
    code("""
    report([r for r in clock if r['source']=='D=2'],
           'bits','spacing','w0','nearest','hit','clock_fidelity','qpe_time')
    report([r for r in filt if r['detuning']==0 or r['source']=='D=2'],
           'source','detuning','survival','fidelity','attempts','cycles','rodeo_time')
    """)
    md(r"""
    **Optional bridge after the first report.** Explain why adding one clock bit may reduce the hit probability.
    Evaluate how precisely you must know the target to make the filter useful.

    **First report.** Compare at least two preparations using energy error, $w_0$, and the cost of verifying
    the final energy. Include a check you wrote yourself. Keep the three `train_D*.npz`
    files and `training.csv`. Predict whether $D=2$ will suffice for each learning task.

    ## 4. Reopen the states and design the learning experiment

    After restarting, run the setup cell at the top and continue here. The test groups
    stay outside the fitting interface. Features are physical states $x_D(\chi)$.
    Supervision uses the **exact** promoted fraction

    $$y(\chi)=\langle\psi_0(\chi)|(J_z+4)/8|\psi_0(\chi)\rangle.$$

    Direct readout on $x_D$ estimates a possibly biased population. We ask whether
    supervision can correct it. Both regression kernels use the same preparation method
    at training and inference. A separate compression task tests transfer to exact states.
    """)
    code("""
    train = load_training(out)
    truth = occupation(train[0].states)
    for d, b in train.items():
        np.testing.assert_array_equal(b.index, train[0].index)
        print(f'D={d}   {b.states.shape}   largest training population error '
              f'{max(abs(occupation(b.states) - truth)):.6g}')
    """)
    md(r"""
    ### What information is available?

    If the coupling is supplied with a query, a useful control needs no quantum state.
    Interpolate the two bracketing training labels as a function of $\chi$ and continue the
    end secant outside the training range. This is the `known_chi` column. It is identical
    for all preparation methods. If the only input is a state of unknown coupling, this
    control is unavailable. Explain which comparison fits your intended use.

    ### Supervised prediction

    For computational probabilities $p_x(z)=|x_z|^2$, compare the classical kernel
    $k_p(x,z)=p_x^\mathsf{T}p_z$ and the fidelity kernel $k_F(x,z)=|x^\dagger z|^2$.
    Both ignore global phase. Solve $(G+\lambda I)\alpha=y$ with no intercept.
    Choose $\lambda$ separately for each model on validation.

    Assume an ideal training Gram matrix. Measure each query overlap using $m=1000$
    independent all-zero tests after inverse preparation. The conditional variance is
    $\sum_i\alpha_i^2 k_i(1-k_i)/m$. For the direct measurement use the same total
    number of query preparations and average the fraction of ones per complete string.
    This comparison omits inverse circuit depth, training and the cost of labels.

    **Before fitting**, record the rejection tolerance and shot budget. Predict whether
    using ideal validation loss to choose the ridge will still work at finite $m$.
    """)
    code("""
    m, tolerance = 1000, 1e-3
    plan, val = fit_stage(out, tolerance=tolerance, per_pair=m)
    for d, fits in plan.kernels.items():
        print(f'D={d}  selected ridges', {key: fit.ridge for key,fit in fits.items()})
    report(val, 'D','known_chi','direct_shots','linear','ideal','ideal_shots','finite','finite_shots')
    """)
    md(r"""
    `ideal` and `finite` use noiseless and shot-aware validation respectively.
    The `_shots` columns report $\sqrt{\mathrm{mean}(\mathrm{bias}^2+\mathrm{variance})}$.
    The remaining columns omit readout noise. Predictions are unconstrained, so an
    unstable fit can yield errors greater than one. `linear` requires the full probability vector.

    **Independent noise check.** Compare the analytic standard deviation with repeated
    binomial trials at one training input. Explain why an accurate noiseless prediction
    can coexist with a large readout variance. Repeat at a different budget.
    """)
    code("""
    query = train[2].states[[train[2].at()]]
    rng = np.random.default_rng(5419)
    for name in ('ideal', 'finite'):
        fit = plan.kernels[2][name]
        k = (abs(query.conj() @ fit.train.T)**2).ravel().clip(0, 1)
        trials = (rng.binomial(m, k, size=(2000, len(k))) / m) @ fit.alpha
        print(f'{name:6}  coefficient norm {np.linalg.norm(fit.alpha):.4g}  '
              f'predicted SD {fit.fidelity_sd(query,m)[0]:.4g}  '
              f'empirical SD {trials.std(ddof=1):.4g}')
    """)
    md(r"""
    ## 5. Compress a family of states

    Form the **uncentered** matrix $A_D=[x_1,\ldots,x_T]/\sqrt{T}$.
    The smallest possible mean rejection of a rank-$K$ subspace on these inputs
    is $\sum_{a>K}s_a(A_D)^2$. Compare this with the Chapter 12 staircase encoder
    (up to eight intermediate directions). Its accepted subspace has orthonormal
    columns $Q$. For a normalized input $x$,

    $$p=\|Q^\dagger x\|^2,\qquad \ell=1-p,\qquad
    x_{\rm dec}=QQ^\dagger x/\sqrt p \quad (p>0).$$

    $K=2,4$ means one or two latent qubits. $D$ instead limits the Schmidt rank
    across spatial cuts. Compare loss on the fitting states, on exact states at
    **identical couplings**, and on exact validation states. The singular-value bound
    applies only to the ensemble used to compute it.
    """)
    code("""
    report(plan.validation, 'D','K','source_bound','fit','exact_train','exact_validation')
    print('Chosen (D, K)', plan.selected)
    """)
    md(r"""
    **Decision rule.** Among nonzero $D$ meeting the mean exact-validation tolerance,
    select the smallest $K$, breaking ties with the smallest $D$. If none qualifies,
    report that outcome. The exact source `D=0` serves as a control.
    The arrays and decisions are now saved in `frozen.npz` and `choices.json`.

    **Stop here.** Write down the selected pair, the two fidelity ridges at $D=2$,
    and the test group you expect to be hardest. Explain why the best apparent training
    loss could be misleading. Keep this record unchanged after seeing the tests.
    """)
    code("""
    # Add your signed-off reasoning in a Markdown cell above.
    frozen = load_plan(out)
    assert frozen.selected == plan.selected
    print('Prepared for testing with', frozen.per_pair, 'shots per overlap.')
    """)
    md(r"""
    ## 6. One evaluation on three kinds of unseen coupling

    Apply the saved models. The rows for the other candidate encoders are diagnostic
    comparisons. Do not use them to change the decision.
    """)
    code("""
    reg, enc = evaluate(out)
    report(reg, 'split','D','known_chi','direct_shots','linear','ideal','finite_shots')
    chosen = [r for r in enc if r['selected']]
    if chosen:
        report(chosen, 'split','D','K','rejection','worst','accepted_shift')
    else:
        print('No eligible encoder. Report the validation failure.')
    """)
    md(r"""
    **Chapter 15 comparison.** Keep the preparation fixed. How much does a second latent
    qubit reduce mean rejection in each group? Calculate the absolute reduction and the
    reduction factor. The largest wins under these two definitions need not coincide.
    """)
    code("""
    for d in (2, 4):
        for part in SPLITS[2:]:
            loss = {r['K']: r['rejection'] for r in enc if (r['D'],r['split']) == (d,part)}
            print(f"D={d}  {part:>14}   K=2 {loss[2]:.7f}   K=4 {loss[4]:.7f}   "
                  f"drop {loss[2]-loss[4]:.7f}   ratio {loss[2]/loss[4]:.1f}")
    """)
    code("""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout='constrained')
    parts = list(SPLITS[1:])
    xt = np.arange(len(parts))
    for j, (key, name) in enumerate([('direct_shots','Direct Z'), ('finite_shots','Fidelity ridge')]):
        yy = [r[key] for r in val+reg if r['D']==2]
        axes[0].bar(xt + (j-.5)*.36, yy, .36, label=name, color=palette[j])
    axes[0].set(title='Population prediction at D = 2', ylabel='Root expected squared error',
                ylim=(0, 1.37*max(r[k] for r in val+reg if r['D']==2 for k in ('direct_shots','finite_shots'))))
    axes[0].legend(fontsize=9, ncol=2, loc='upper center')
    axes[1].set_ylim(3e-4, .16)
    for j, d in enumerate((2, 4)):
        v = next(r['exact_validation'] for r in plan.validation if (r['D'],r['K'])==(d,2))
        losses = [v]+[r['rejection'] for r in enc if (r['D'],r['K'])==(d,2)]
        axes[1].plot(xt, losses, 'o-', color=palette[j], label=f'D = {d}')
    axes[1].axhline(tolerance, color='#475466', ls='--', label='Tolerance')
    axes[1].set(title='One latent qubit on exact inputs', ylabel='Mean rejection', yscale='log')
    axes[1].legend(fontsize=8, loc='upper left', ncol=2)
    for ax in axes:
        ax.set_xticks(xt, parts, rotation=23, ha='right')
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    show(fig)
    """)
    md(r"""
    **Second report.** `accepted_shift` is the mean of the absolute population changes,
    with one equal weight per exact input after successful decoding. Prove the per-input
    bound $|\Delta y|\leq\sqrt{\ell}$ using the trace distance of two pure states.
    Does the selected encoder meet the threshold on average? On every state? Explain
    the difference between preparation error and failure to generalize.

    **Extend the investigation.** For example, use only the validation data to derive the
    crossover budget where the fixed shot-aware fit and direct measurement have the same
    expected squared error. Test your formula with several shot counts and report when
    a positive crossover does not exist. If you change a model after inspecting tests,
    label the analysis exploratory and specify a fresh set of couplings for confirmation.

    Bring both reports together in one recommendation. State which preparation and
    measurement you would use for a new coupling, whether you would compress it, and
    what would make you change that decision. Include the cost of getting the training
    labels and the five-dimensional classical solution in your comparison.
    """)
    return book


if __name__ == "__main__":
    print(nb.writes(build()))
