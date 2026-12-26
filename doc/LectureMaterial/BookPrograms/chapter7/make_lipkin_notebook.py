"""Generate the dedicated Lipkin laboratory with stable cell identifiers.

Run python3 make_lipkin_notebook.py > lipkin_comparison.ipynb and execute
the notebook in the book or next to the portable laboratory's modules.
"""
import hashlib
import sys
import nbformat as nb

book = nb.v4.new_notebook(metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})


def add(text, kind="markdown"):
    text = text.strip()
    cell = getattr(nb.v4, "new_" + kind + "_cell")(text)
    cell["id"] = hashlib.sha256(text.encode()).hexdigest()[:12]
    book.cells.append(cell)


def code(text):
    add(text, "code")


add(r"""
# Six estimates of the Lipkin ground energy

**Chapters 4–7 · Section 7.5.4 · Exercise 15**

Can we estimate $E_0$ to within $0.01$ in at least 95% of complete trials? We repeat the two-pair experiment on four Lipkin doublets. A trial ends when the algorithm reports one number. All measurements used to choose that number count, including rejected probes, training shots and fresh readout.

The comparison uses ideal circuits simulated with NumPy. We draw finite samples from the circuit probabilities. Exact diagonalization is reserved for validation. Before running the cells, predict which method minimizes the total number of CNOTs and which has the shortest individual circuit.

Run all cells in order with Python, NumPy, Matplotlib and IPython. Keep the Python modules together in the extracted laboratory or use the course repository. The cells do not write files unless you enable the final export.
""")

code('''
from pathlib import Path
import io
import sys
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image

root = Path.cwd().resolve()
folders = [p for d in (root, *root.parents) for p in (d, d / "BookPrograms" / "chapter7",
                                                       d / "doc" / "Book" / "BookFYS5419" / "BookPrograms" / "chapter7")]
src = next((p for p in folders if (p / "lipkin_comparison.py").is_file()), None)
if src is None:
    raise FileNotFoundError("Open the notebook in the extracted laboratory or the course tree.")
sys.path.insert(0, str(src))
import lipkin_dynamics as dyn
import lipkin_comparison as lab
import pairing_comparison as pair

def show(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=135, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue(), width=820))

print("Trials per method", lab.TRIALS, "   seed", lab.SEED, "   shots per final basis", lab.READOUT)
''')

add(r"""
## 1. A search window from the Hamiltonian

At $\epsilon=2$, $V=-1/3$ and $W=-1/4$, the static model is
$$
H=-\sum_p Z_p-\frac{7}{24}\sum_{p<q}X_pX_q+\frac{1}{24}\sum_{p<q}Y_pY_q.
$$
Qubit zero is leftmost. Each $|0\rangle$ denotes the lower level. Acting on equal bits gives a double flip of strength $V$, while acting on unequal bits exchanges them with strength $W$. The diagonal entries depend only on Hamming weight.

Use the row radii to bound the spectrum. The energy of $|0000\rangle$ bounds $E_0$ from above. By interlacing, a lower bound on the smallest eigenvalue after deleting the reference row and column also bounds the first excited energy from below.
""")

code('''
H, ref, D = dyn.H, dyn.REF, dyn.SYMMETRIC

def bounds(A):
    d = np.diag(A)
    r = np.abs(A).sum(axis=1) - abs(d)
    return (d-r).min(), (d+r).max()

lo, hi = bounds(H)
upper = ref @ H @ ref
excited = bounds(H[1:, 1:])[0]
print(f"Spectrum in [{lo:g}, {hi:g}],  ground energy in [{lo:g}, {upper:g}],  E1 >= {excited:g}")
assert np.allclose([lo, hi, upper, excited], [-6, 6, -4, -3.75])
assert upper < excited
''')

add(r"""
## 2. Run the experiments before scoring

| Method | What is measured? | Budget per estimate |
|---|---|---|
| Fourier, Chapter 4 | Hann-windowed maximum on 2,001 energies | 127 times, two quadratures, four shots each |
| QPE, Chapter 5 | Median of all nine signed clock readings | Ten bits, zero origin |
| Rodeo, Chapter 7 | Most accepted probes at each resolution | Eight probes per candidate, four grids |
| Ramp, Chapter 4 | Energy after switching on all bonds | 40 slices, $T=5$ |
| Growth, Chapter 7 | Energy after adding five bonds to a solved seed | Same schedule plus one seed CNOT per preparation |
| VQE, Chapter 6 | Energy of a freshly trained one-layer state | Three sweeps with 256, 1,024 and 4,096 shots per basis |

The last three methods each use 200,000 **additional** preparations per basis for readout. The Python modules implement the model, sampled VQE and common measurement protocols. The pairing and Lipkin runs use the same seed and estimator conventions. We compare pointwise intervals, with no assumption that the two model runs are statistically independent.
""")

code('''
data = lab.run()
pair_data = pair.run()
print("First measured rodeo scan")
for stage in data["Rodeo"]["trace"]:
    print(f"m = {stage['cycles']:2d}   winner = {stage['winner']:10.7f}   survivors = {stage['counts']}")
print("Mean measured ancilla cycles per scan", data["Rodeo"]["cycles"].mean())
print("First five estimates")
for name, record in data.items():
    print(f"{name:8s}", np.round(record["energy"][:5], 6))
''')

add(r"""
## 3. Check the physics independently

The fully symmetric even subspace is spanned by normalized equal sums of strings of weight 0, 2 and 4. Six double flips give the off-diagonal element $\sqrt{6}V$. Four exchanges give the central diagonal entry $4W$. Check this block against the full Hamiltonian. The calculations above used all 16 amplitudes.

For spectroscopy we use $\tau=2\pi/14$ with eight second-order steps. Extract the lowest eigenphase energy on the signed branch. Holding $\tau$ fixed while doubling the number of steps tests the splitting error separately from the shot count.
""")

code('''
block = D.T @ H @ D
print("Symmetric even block")
print(np.round(block, 7))
assert np.allclose(H @ D, D @ block)
levels, eigenvectors = np.linalg.eigh(H)
E0, ground = levels[0], eigenvectors[:, 0]
assert np.isclose(np.linalg.eigvalsh(block)[0], E0)
print(f"E0 = {E0:.10f}    reference probability = {abs(ref @ ground)**2:.8f}")
for r in (2, 4, 8, 16, 32):
    U = np.linalg.matrix_power(dyn.step(lab.TAU/r), r)
    digital = (-np.angle(np.linalg.eigvals(U)) / lab.TAU).min()
    print(f"{r:2d} steps    digital energy {digital:.9f}    bias {digital-E0:+.8f}")
''')

add(r"""
## 4. Accuracy and cost per reported energy

Every trial contributes to the mean absolute error (MAE), root-mean-square error (RMSE) and 95th percentile of the absolute error. The intervals are pointwise 95% Wilson intervals for the hit probability. A perfect sample provides a lower confidence limit smaller than one.

The gate convention uses 96 CNOTs per controlled step and 30 per uncontrolled step. A ten-bit readout inverse QFT adds 90 CNOTs to each shot. The last column is the largest CNOT count in one circuit. It is a gate count, not a depth after scheduling. Routing, resets, fault tolerance and classical processing are excluded.
""")

code('''
rows = lab.score(data)
pair_rows = pair.score(pair_data)
lab.print_results(rows)
print()
print("Method     Pairing hits  Lipkin hits   Pairing total CX   Lipkin total CX")
for a, b in zip(pair_rows, rows):
    assert a["method"] == b["method"]
    print(f"{a['method']:8s}   {a['hits']:8d}   {b['hits']:9d}   {a['cnots']:16,.0f}   {b['cnots']:15,.0f}")
show(lab.comparison_figure(rows))
''')

add(r"""
## 5. Why do eight clock bits sometimes suffice?

For origin $c$, use $e^{ic\tau}U$ and decode $E_y=c-14y_s/2^m$, where $y_s$ is the signed clock integer. A median of nine readings must be a grid point. Check the nearest bin **after** the experiment for the two origins fixed by the spectral bounds, $5$ for pairing and $0$ for Lipkin.

Write $p_-$ and $p_+$ for the probabilities below and above the acceptance interval for one reading. At least five misses on the same side are needed for the median to miss. The two events are disjoint, so
$$P_{\rm hit}=1-B_9(p_-)-B_9(p_+),\qquad B_9(p)=\sum_{j=5}^9\binom{9}{j}p^j(1-p)^{9-j}.$$
We use the actual inverse-QFT distribution of the simulated circuit. This is a diagnostic calculation, with no new measurements or postselection.
""")

code('''
from pairing_spectra import clock as pairing_clock
for name, clock, exact in [("Pairing", pairing_clock, np.linalg.eigvalsh(pair.H)[0]),
                           ("Lipkin", lab.clock, E0)]:
    print(name, "       nearest     abs. error  single hit  median hit")
    for m in (8, 9, 10):
        grid, prob = clock(m)
        near = grid[np.argmin(abs(grid-exact))]
        single = lab.median_hit_probability(grid, prob, exact, repeats=1)
        median = lab.median_hit_probability(grid, prob, exact)
        print(f"{m:2d} bits   {near:12.8f}    {abs(near-exact):.6f}    {single:.6f}    {median:.6f}")
''')

add(r"""
Shift $c$ by a fraction $f$ of the bin spacing $\Delta=14/2^m$ in both the evolution and decoding. If the nearest unshifted bin is $e$, solve $|e+f\Delta-E_0|\leq 0.01$. Check the endpoints of your interval against panel (b). Even when a bin lies in the interval, its probability matters.
""")

code('''
grid, _ = lab.clock(8)
near = grid[np.argmin(abs(grid-E0))]
spacing = 14 / 2**8
allowed = (E0 - near + np.array([-1, 1])*lab.TOLERANCE)/spacing
print("Eight-bit admissible shifts over one centered bin", np.round(allowed, 6))
print("Smallest error at half a bin", np.min(abs(grid + spacing/2 - E0)))
for m in (8, 10):
    print(m, "bits, median hit probabilities at shifts 0, -0.4 and 0.5", lab.clock_sweep(m, [0, -.4, .5]))
show(lab.transfer_figure(rows, pair_rows))
''')

add(r"""
For ten bits the nearest grid point is always within the tolerance, since half a bin is $0.00684$. Yet a shift of $-0.4$ bins drives the hit probability below 95%. Having a bin in the acceptance interval is necessary. The spectral weight in that interval determines how often we succeed.

## 6. Growth and the symmetric subspace

The seed is $\cos\theta\,|0000\rangle+\sin\theta\,|1100\rangle$ with $\tan(2\theta)=1/6$. Prepare it by $R_y(2\theta)$ on qubit zero and one CNOT. Growth keeps bond $(0,1)$ at full strength and turns on the other five as $\sin^2(\pi t/2T)$. The ramp applies this schedule to all six bonds. The field stays on throughout both paths.

Each bond preserves parity. The full ramp Hamiltonian also preserves total spin. Its individual bond matchings may break permutation symmetry. Growth singles out the seed even in continuous time. Compare the probability of an odd number of excitations with $1-\|D^\dagger\psi\|^2$. Can halving the time step remove both sources of error?
""")

code('''
odd = np.array([bin(j).count("1") % 2 == 1 for j in range(16)])
print(f"Initial probability outside the symmetric even block for growth = {dyn.leakage(dyn.seed()):.7f}")
print("Path    slices   energy excess    odd parity   outside block   previous/current leakage")
for name, prepare in [("Ramp", dyn.ramp), ("Growth", dyn.growth)]:
    previous = None
    for steps in (20, 40, 80, 160, 320):
        state = prepare(5., steps)
        excess = np.vdot(state, H @ state).real - E0
        odd_prob = np.sum(abs(state[odd])**2)
        leakage = dyn.leakage(state)
        ratio = previous/leakage if previous is not None and leakage > 0 else np.nan
        print(f"{name:7s} {steps:5d}    {excess:12.8f}    {odd_prob:.2e}     {leakage:.3e}      {ratio:8.2f}")
        previous = leakage
        assert odd_prob < 1e-14 and excess > -1e-12
''')

add(r"""
## 7. Where do the VQE shots go?

Apply the $XX$, $YY$ and $Z$ groups in that order. Use $u=(-7\theta_X/12,\theta_Y/12,4\theta_Z)$, initially $(0,0,-\pi/2)$. For the transverse generators the eigenvalues are $-1,0,3$. Differences of eigenvalues give Fourier degrees up to four. For the last rotation only degree one enters. At each coordinate, sample $2d+1$ uniform shifts and minimize the interpolant on a local grid. The 9, 9 and 3 energy evaluations cost $3(9+9+3)(256+1024+4096)$ preparations.

For $M$ the sum of four signs in one measured string, the three basis scores are $-M$, $-7(M^2-4)/48$ and $(M^2-4)/48$. Sampling whole strings retains covariances among the six products. Compare the true expectations of the trained states to fresh measurements. The variational bound applies to an expectation, and a finite sample can fall below $E_0$. Compare with the one-layer result in Chapter 6, where optimization with exact expectations gave an energy excess of about $0.00049$.
""")

code('''
trained = data["VQE"]
states = trained["states"]
true_energy = np.einsum("bi,ij,bj->b", states.conj(), H, states).real
readout = trained["energy"] - true_energy
assert np.min(true_energy) >= E0 - 1e-12
assert trained["training"] == 3 * 21 * sum(lab.TRAINING_SCHEDULE)
print(f"Training preparations {trained['training']:,}    fresh preparations {3*lab.READOUT:,}")
print(f"Mean state error {np.mean(true_energy-E0):.7f}   mean infidelity {np.mean(1-abs(states @ ground)**2):.7f}")
print(f"Readout bias {readout.mean():+.7f}   readout standard deviation {readout.std(ddof=1):.7f}")
print("Measured energies below the ground energy", np.count_nonzero(trained["energy"] < E0))
''')

add(r"""
## 8. Reduce the final measurement budget

Keep the optimization schedule, use a new seed and halve the shots per final basis. Only the three direct estimates depend on this budget. Compare the empirical frequencies and their intervals. A change of seed changes the training samples, so the differences here describe repeated experiments.

Finally impose a limit of 10,000 CNOTs per circuit. Which methods meet both constraints at their original settings? Would the same choice minimize the total gate count?
""")

code('''
half = lab.score(lab.run(seed=lab.SEED + 17, readout=lab.READOUT//2))
print("Half budget, seed", lab.SEED + 17, "shots per final basis", lab.READOUT//2)
print("Method    full hits   half hits    95% interval at half budget   half-budget preparations")
for a, b in zip(rows[3:], half[3:]):
    assert a["shots"] - b["shots"] == 3*(lab.READOUT - lab.READOUT//2)
    print(f"{a['method']:8s}    {a['hits']:4d}        {b['hits']:4d}        "
          f"[{b['low']:.4f}, {b['high']:.4f}]                {b['shots']:,.0f}")
cap = 10_000
print("Eligible with the original budgets", [r["method"] for r in rows
      if r["max_cnots"] <= cap and r["success"] >= lab.TARGET])
print("Fewest CNOTs overall at the original budgets", min(rows, key=lambda r: r["cnots"])["method"])
''')

add(r"""
At these settings the ramp and growth still reach the empirical target after the cut. VQE has already spent shots on training and retains a positive state error. Its half-budget readout misses the target. A useful next experiment is to keep the total preparation count fixed and transfer shots between training and readout.

The six settings are examples, without a search for minimum cost. The comparison says nothing about a speedup over classical diagonalization of this small problem. Report your seed, tolerance, single-circuit limit and total costs whenever you change a setting.
""")

code('''
# Optional CSV exports. The full run contains 6,000 individual reported energies.
# lab.write_csv(rows, "lipkin_results.csv")
# lab.write_trials(data, "lipkin_trials.csv")
# lab.write_csv(pair_rows, "pairing_results.csv")
''')

nb.validate(book)
sys.stdout.write(nb.writes(book, version=4) + "\n")
