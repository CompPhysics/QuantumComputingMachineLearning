"""Generate the pairing laboratory next to the chapter notebook.

Run python3 make_pairing_notebook.py > pairing_comparison.ipynb in a
scratch directory. Execute the result in the book tree or with the
pairing modules and energy_benchmark.py beside the notebook. Requires nbformat.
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
# Six estimates of the pairing ground energy

**Laboratory for Chapters 4–7 · Section 7.5.3**

A calculation starts from two pairs occupying the two lowest levels. Its output must be one measured estimate of the ground energy. Can we get within $0.01$ in at least $95\%$ of complete experiments? Is the most economical method the same if there is a limit on the number of gates in a single circuit?

Run the cells in order. In the repository of the lecture notes, the modules are in **BookPrograms/chapter7**. In the portable laboratory, keep the Python files beside this notebook. The numerical work requires NumPy and matplotlib. No hardware access is used.

We simulate ideal gates, with finite sampling and finite time steps. A trial includes the entire optimization or scan. We draw histograms to avoid looping over millions of identical circuit preparations. Each preparation is still charged.
""")
code('''
from pathlib import Path
import sys
import io
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

here = Path.cwd().resolve()
locations = [here] + [p / "BookPrograms" / "chapter7" for p in (here, *here.parents)]
modules = next((p for p in locations if (p / "pairing_comparison.py").is_file()), None)
if modules is None:
    raise FileNotFoundError("Open this notebook in the book tree or beside the pairing modules and energy_benchmark.py.")
sys.path.insert(0, str(modules))
import pairing_comparison as lab
from pairing_dynamics import BASIS, H, REF, step, ramp, growth
from pairing_spectra import DT, TAU, CENTER, clock, time_states, qpe, time_series
from pairing_vqe import measure, ansatz
from pairing_rodeo import scan

def show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))

np.set_printoptions(precision=6, suppress=True)
print("NumPy", np.__version__, "   Seed", lab.SEED)
''')
add(r"""
## 1. Determine the prior without solving the model

For four levels and two pairs, $\xi=g=1$, use the seniority-zero sector. The compact register contains four qubits. We store only its six configurations of Hamming weight two. In the ordered basis $01,02,03,12,13,23$ the diagonal is $2(p+q)-1$. Moving a single pair contributes $-1/2$. The diagonal includes the two self-interaction terms.

The off-diagonal row sums put every energy in $[-1,11]$. The variational upper bound from the starting determinant gives $E_0\le1$. Remove its row and column and repeat the lower-bound calculation. By eigenvalue interlacing the smallest eigenvalue of this principal submatrix is at most the first excited energy. How many levels can lie in $[-1,1]$?
""")
code('''
def row_bounds(A):
    d = np.diag(A)
    radius = np.sum(np.abs(A), axis=1) - np.abs(d)
    return (float(min(d - radius)), float(max(d + radius)))

print("Occupied levels", BASIS)
print(H)
print("Spectrum enclosed by", row_bounds(H))
print("Ground-energy interval", (row_bounds(H)[0], REF @ H @ REF))
print("Lower bound on the first excited energy", row_bounds(H[1:, 1:])[0])
assert np.allclose(step(DT).conj().T @ step(DT), np.eye(6))
''')
add(r"""
## 2. Run the experiment before looking up the answer

The default settings are those of Tables 7.5 and 7.6. Each stream of random measurements is independent. The three spectroscopy methods use $U=S_2(\delta)^8$ with $\tau=2\pi/14$ and $\delta=\tau/8$. The time interval between samples is $\tau$. The other three methods pay for fresh preparations in each measurement basis.

| Chapter | Protocol | Rule for reporting the energy |
|---|---|---|
| 4 | Fourier | Largest Hann-windowed peak in the prior interval |
| 5 | QPE | Median of nine ten-bit energy readings, keeping all outcomes |
| 7 | Rodeo | Winner of the fourth finite-shot scan |
| 4 | Ramp | Three grouped sample means after switching on the interaction |
| 7 | Growth | Same readout after adding two levels to a two-level seed |
| 6 | VQE | Fresh grouped readout after three finite-shot optimization sweeps |

The next cell is the full experiment. The first four diagnostic sections below use only the recorded data and the approximate circuit model. The exact ground energy enters in Section 5.
""")
code('''
trials, seed = 1000, lab.SEED
data = lab.run(trials=trials, seed=seed)
print("Method     First five reported energies")
for name, rec in data.items():
    print(f"{name:9s}", rec["energy"][:5])
''')
add(r"""
## 3. Two ways to use the same time evolution

For the Fourier calculation, measure both quadratures of $\langle1100|U^k|1100\rangle$ with four shots each for $k=1,\ldots,127$. We know the value at zero. Search 2,001 grid points. The spacing of the search grid and the physical width of the peak have different meanings.

For QPE, shift the Hamiltonian by $5I$ and use the signed integer $y_s$ corresponding to the clock measurement. The energy grid is $5-14y_s/2^m$. The second panel shows the **single-clock probabilities** from a simulation of the inverse Fourier transform. The estimator only observes sampled bins.
""")
code('''
fourier, phase = data["Fourier"], data["QPE"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
axes[0].plot(fourier["grid"], fourier["spectrum"], color="#00746f")
axes[0].axvline(fourier["energy"][0], color="#ae421e", ls="--", lw=1)
axes[0].set(title="Fourier spectrum of the first trial", xlabel="Candidate energy", ylabel="Peak magnitude")
visible = phase["prob"] > .0001
axes[1].vlines(phase["grid"][visible], 0, phase["prob"][visible], color="#18364c")
axes[1].set(title="One ten-bit clock", xlabel="Decoded energy", ylabel="Probability", xlim=(-1, 10))
fig.tight_layout()
show(fig)
print("QPE medians and frequencies", np.unique(phase["energy"], return_counts=True))
''')
add(r"""
## 4. Locate the resonance with one ancilla

A cycle accepts the unnormalized state $(I+e^{iEt}U^{t/\tau})|\psi\rangle/2$. Test eight fresh probes at every candidate with times $\tau,2\tau,\dots,2^{m-1}\tau$. Stop each probe at the first rejection. For $z=e^{i(E-\varepsilon)\tau}$ the all-zero amplitude on a component of energy $\varepsilon$ is

$$
\prod_{j=0}^{m-1}\frac{1+z^{2^j}}{2}
=\frac{1}{2^m}\sum_{x=0}^{2^m-1}z^x .
$$

This dyadic schedule has the response of a uniform clock at a single candidate. Every step in the search costs preparations. The four grids use 4, 6, 8 and 10 cycles, with random tie breaking among the largest counts. Compare the number of initial probes with the number of individual ancilla measurements.
""")
code('''
rodeo = data["Rodeo"]
for row in rodeo["trace"]:
    print(f"Grid {row['level']}, up to {row['cycles']} cycles")
    print("  candidates", row["energies"])
    print("  survivors ", row["counts"], "  selected", row["winner"])
print("Mean preparations, measured cycles and controlled steps")
print([float(rodeo[key].mean()) for key in ("shots", "cycles", "steps")])

# Independent check of the kernel identity at a candidate on the QPE grid.
m = 10
E = phase["grid"][np.argmax(phase["prob"])]
v = REF.astype(complex)
U = np.linalg.matrix_power(step(DT), 8)
for j in range(m):
    v = (v + np.exp(1j * E * TAU * 2**j) * (U @ v)) / 2
    U = U @ U
print("All-zero probability and clock probability", np.vdot(v, v).real, phase["prob"].max())
assert np.isclose(np.vdot(v, v).real, phase["prob"].max())
''')
add(r"""
## 5. Measure a state and pay for every copy

The ramp increases the coupling from zero. Growth retains the full interaction on levels 0 and 1 and switches on terms involving the new levels. Both use $T=5$ and forty symmetric midpoint steps. VQE applies four pair transfers from the occupied to the empty levels. All three need a readout.

One $Z$ shot on $pq$ contributes $2(p+q)-1$. In each of the $X$ and $Y$ settings, use the same four signs $s_p=\pm1$ to score all six pair correlators. The contribution is $[4-(\sum_p s_p)^2]/8$. Summing the **three means** preserves the covariance within a setting. The $X$ and $Y$ probabilities coincide in this sector, but their samples are independent.

During VQE a single rotation has frequency content $0,\pm1$ in the amplitudes, hence $0,\pm1,\pm2$ in the energy. Five measured values suffice to fit that trigonometric polynomial. We optimize the fitted value locally on a grid of 257 displacements, then move to the next angle. The final validation batch is independent.
""")
code('''
print("Shots used to fit four angles over three sweeps", 4 * 5 * 3 * (128 + 512 + 2048))
print("Shots used in the final energy measurement", 3 * lab.READOUT)
assert data["VQE"]["training"] == 161280
assert np.allclose(ansatz(np.zeros(4))[0], REF)

# An abbreviated independent measurement. Each of these states is prepared again.
rng = np.random.default_rng(seed + 1)
for prepare in (ramp, growth):
    psi = prepare()
    copies = np.broadcast_to(psi, (1000, 6))
    values = measure(copies, 5000, rng)
    print(f"{prepare.__name__:8s}  mean {values.mean():.6f}   standard deviation {values.std(ddof=1):.6f}")
''')

add(r"""
## 6. Open the reference calculation and score every trial

A successful trial obeys $|\widehat E-E_0|\le 0.01$. We report the observed fraction, its pointwise 95% Wilson interval, signed bias, mean absolute error, root-mean-square error and the 95th percentile of absolute error. Even a perfect observed fraction has uncertainty. These intervals quantify sampling variability for the chosen protocols. They do not bound hardware errors or establish optimality.
""")
code('''
levels, vectors = np.linalg.eigh(H)
E0 = levels[0]
print("Sector spectrum", levels)
print(f"Exact ground energy {E0:.10f}   Starting weight {abs(vectors[:,0] @ REF)**2:.8f}")
rows = lab.score(data)
lab.print_results(rows)
show(lab.comparison_figure(rows))
''')
add(r"""
### Why do two methods with similar success rates have such different RMS errors?

Look at the QPE outcomes outside the prior. Compute a second estimator by clipping every median to the interval $[-1,1]$. Use no extra measurements and retain all trials. Separately compare the trained or ramped states with their measured energies. A direct sample can fall below the ground energy even though the exact expectation satisfies the variational bound.
""")
code('''
median = phase["energy"]
for label, readings in (("raw", median), ("clipped", np.clip(median, -1, 1))):
    err = readings - E0
    print(f"{label:8s}  RMS {np.mean(err**2)**.5:.6f}   hits {np.sum(abs(err) <= .01)}")
print("Reports beyond the upper bound", median[median > 1])
for name in ("Ramp", "Growth", "VQE"):
    v = np.atleast_2d(data[name]["states"])
    expectation = np.sum(v.conj() * (v @ H.T), axis=1).real
    assert np.min(expectation) >= E0 - 1e-12
    print(f"{name:8s}  mean state bias {np.mean(expectation-E0):.6f}   "
          f"fraction measured below E0 {np.mean(data[name]['energy'] < E0):.3f}")
''')
add(r"""
## 7. Change one resource at a time

**Clock size.** An odd-sample median is itself a bin. If every bin misses the tolerance, repeated readings cannot rescue this estimator. Compare the ten-bit result with a nine-bit clock. Recompute for a shifted clock origin such as 5.005. Keep the spectral interval inside the branch.

**Time step.** Hold $\tau$ fixed while refining its subdivision. The simulator can diagonalize the digital propagator for this diagnostic. Its phases are unavailable to the estimator. The effective energy error should decrease by approximately four on halving the step.
""")
code('''
for bits in (8, 9, 10, 11):
    result = qpe(trials, np.random.default_rng(seed+bits), bits=bits, repeats=9)
    nearest = np.min(abs(result["grid"] - E0))
    hit = np.mean(abs(result["energy"] - E0) <= .01)
    print(f"{bits:2d} bits   closest error {nearest:.7f}   hit fraction {hit:.3f}")
print()
for r in (2, 4, 8, 16, 32):
    U = np.linalg.matrix_power(step(TAU/r), r)
    energies = CENTER - np.angle(np.exp(1j*CENTER*TAU)*np.linalg.eigvals(U))/TAU
    print(f"{r:2d} steps per interval   digital energy {energies.min():.9f}   bias {energies.min()-E0:+.8f}")
''')
add(r"""
**Shot budget.** Halve the final shots per setting, keeping the VQE training schedule unchanged. The standard deviation of the measurement noise should grow by $\sqrt{2}$. The preparation errors remain. Compare the 95% intervals before interpreting a small difference between the two paths.
""")
code('''
half = lab.run(trials=trials, seed=seed+17, readout=lab.READOUT//2)
lab.print_results([r for r in lab.score(half) if r["method"] in ("Ramp", "Growth", "VQE")])
''')
add(r"""
## 8. A design exercise

Suppose at most 10,000 CNOTs can be used in one uninterrupted preparation and readout. Which settings remain feasible? Among those, minimize total CNOTs subject to the success criterion. Then try another schedule for the optimizer or another controlled time step. Tune on one seed, validate on a different one, and include failed trials.

The count includes 30 CNOTs per ramp or growth step, 96 per controlled step, 90 for a ten-bit inverse Fourier transform and 16 for the four-transfer ansatz. The clock uses ten ancillary qubits. The Fourier and rodeo methods use one each. Routing, readout latency, error correction and noise are excluded. The classical comparison for this small example is a single six-dimensional diagonalization. Scaling to more levels would require a new experiment.
""")
code('''
limit = 10_000
print("Eligible at the observed single-circuit limit")
for row in sorted(rows, key=lambda r: r["cnots"]):
    if row["max_cnots"] <= limit:
        print(f"{row['method']:8s}   hits {row['success']:.1%}   total {row['cnots']:,.0f}")
# To export the results, uncomment the next line.
# lab.write_csv(rows, "pairing_results.csv")
''')

nb.validate(book)
sys.stdout.write(nb.writes(book, version=4) + "\n")
