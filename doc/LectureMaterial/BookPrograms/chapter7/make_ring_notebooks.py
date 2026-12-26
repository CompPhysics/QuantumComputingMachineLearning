"""Make two independent unexecuted notebooks. Supply the destination directory."""
from pathlib import Path
import argparse
import hashlib
import nbformat as nb


def laboratory(name):
    spin = name == "Heisenberg"
    book = nb.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    })

    def add(source, kind="markdown"):
        text = source.strip().replace("@MODEL@", name)
        cell = getattr(nb.v4, "new_"+kind+"_cell")(text)
        cell.id = hashlib.sha256(text.encode()).hexdigest()[:12]
        book.cells.append(cell)

    def code(text):
        add(text, "code")

    add(r"""
# Six ways to measure the energy of a four-site @MODEL@ ring

**Chapters 4–7 · Section 7.5.5**

A hit means $|\widehat E-E_0|\leq 0.01$. Can we achieve at least 95% hits in 1,000 complete trials? Count every preparation, also those used in a rejected probe or a variational training sweep. Count entangling basis changes as well as the circuit that prepares the state.

Run all cells in order. Use the course repository or keep the Python modules together beside the extracted notebook. NumPy simulates ideal unitary operations and samples finite histograms. No quantum device, network access or exact energy input is required. Exact solutions enter the checks after the measured experiment.
""")
    code('''
from pathlib import Path
import io, sys
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

here = Path.cwd().resolve()
paths = [p for d in (here, *here.parents) for p in
         (d, d/"BookPrograms"/"chapter7", d/"doc"/"Book"/"BookFYS5419"/"BookPrograms"/"chapter7")]
folder = next((p for p in paths if (p/"ring_comparison.py").is_file()), None)
if folder is None:
    raise FileNotFoundError("Open the extracted laboratory or the notebook in the course tree.")
sys.path.insert(0, str(folder))
import ring_comparison as lab
import energy_benchmark as bench
name = "@MODEL@"
model, protocol, vqe = lab.MODELS[name], lab.PROTOCOLS[name], lab.VQE[name]
H, ref = model.H, model.REF

def show(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue(), width=815))

print(name, "sector dimension", len(H), "  reference CNOTs", model.REF_CNOT)
''')

    if spin:
        add(r"""
## 1. What does the sign of a dimer change?

Write $H=A+B$, with $A=\mathbf S_0\cdot\mathbf S_1+\mathbf S_2\cdot\mathbf S_3$ and $B$ the two remaining nearest-neighbor bonds. Here $J=1$ and $\mathbf S=\boldsymbol{\sigma}/2$. We order the two down-spin coordinates as combinations of four sites. The product of singlets has coefficients $(0,1,-1,-1,1,0)/2$.

Each bond has eigenvalues $-3/4$ and $1/4$. Thus the spectrum lies in $[-3,1]$. The singlet covering has energy $-1.5$. The working search window $[-3,-1]$ contains the ground energy. QPE uses origin zero. Try changing both relative signs to plus. The occupation probabilities stay the same. Does the energy?
""")
        code('''
A, B = model.EVEN, model.ODD
neel = model.NEEL
print("Down-spin sites", model.BASIS)
for label, psi in [("Singlets", ref), ("Triplets", abs(ref)), ("Neel", neel)]:
    print(f"{label:10s} <A> = {psi@A@psi:6.3f}  <B> = {psi@B@psi:6.3f}  <H> = {psi@H@psi:6.3f}")
assert np.allclose(H, A+B) and np.isclose(ref@H@ref, -1.5)
''')
    else:
        add(r"""
## 1. Four particles on eight modes

Use $H=K+D$, nearest-neighbor hopping $-1$, $D=4\sum_i n_{i\uparrow}n_{i\downarrow}$ and periodic boundaries. Order all up-spin sites first. The basis index $6i+j$ labels the two occupied up sites and the two occupied down sites. An allowed wrap hop crosses one occupied mode of that spin, which reverses its sign.

The noninteracting ground state is degenerate. Fill $a=(1,1,1,1)/2$ twice and couple $b=(1,0,-1,0)/\sqrt2$ and $c=(0,1,0,-1)/\sqrt2$ to a singlet. In spin-major order the input is $(|ab\rangle|ac\rangle+|ac\rangle|ab\rangle)/\sqrt2$. Its circuit needs three CNOTs for the two-configuration superposition and eight two-mode orbital transformations at two CNOTs apiece. Chapter 6 used a small positive interaction to select a nearby state.

Project the input onto each of the three double-occupancy counts and normalize. Check closure for the uniform $K$ and $D$ independently. The signed clock with origin 4 covers the spectrum since $\|H-4I\|^2\leq48<49$. The input expectation bounds $E_0$ from above.
""")
        code('''
K, D = model.K, model.D
R = model.reference_block()
print("Fixed-spin position pairs", model.BASIS)
print("Block probabilities", abs(R.T @ ref)**2)
for label, op in [("K", K), ("D", D)]:
    reduced = R.T @ op @ R
    assert np.allclose(op @ R, R @ reduced)
    print(label, "in the three-dimensional block")
    print(np.round(reduced, 6))
assert np.allclose(K @ ref, -4*ref) and np.isclose(ref@H@ref, -1.)
print("Reference energy", round(ref@H@ref, 9))
print("Commutator norm of the kinetic matchings",
      np.linalg.norm(model.K_EVEN@model.K_ODD - model.K_ODD@model.K_EVEN))
''')

    add(r"""
## 2. Run the original experiment

| Estimator | What is sampled? |
|---|---|
| Fourier | Two quadratures at 127 positive times, four shots each, Hann window, 2,001 search points |
| QPE | Median of nine ten-bit clock readings, retaining excited-state outcomes |
| Rodeo | Eight probes per energy on four adaptive grids, stopping each probe at its first rejection |
| Ramp | Final energy after a smooth ramp with 40 midpoint slices at $T=5$ |
| Growth | Same duration and slices, starting from two solved dimers |
| VQE | New sampled optimization for each trial followed by independent readout |

The first three methods use the same second-order evolution with $\tau=2\pi/14$ and eight steps per interval. The last three methods use 200,000 fresh preparations per measurement setting. Each trial returns one energy. Inspect the first rodeo search. A candidate is chosen by its number of surviving probes, with ties broken uniformly.
""")
    code('''
data = lab.run(name)
print("Seed", bench.SEED)
for stage in data["Rodeo"]["trace"]:
    print(f"m={stage['cycles']:2d}   winner={stage['winner']:10.7f}   surviving probes {stage['counts']}")
print("Mean measured cycles per rodeo estimate", data["Rodeo"]["cycles"].mean())
for method, trial in data.items():
    print(f"{method:8s}", np.round(trial["energy"][:5], 6))
''')

    add(r"""
## 3. Score every trial

Now diagonalize the full number-conserving matrix. The intervals are pointwise 95% Wilson intervals. Bias, mean absolute error (MAE), root-mean-square error (RMSE) and the 95th percentile of the absolute error include every trial. The two CNOT columns give the mean total per estimate and the largest single circuit. These are counts before routing, error correction or hardware noise.
""")
    code('''
levels, vectors = np.linalg.eigh(H)
E0, ground = levels[0], vectors[:,0]
rows = lab.score(name, data)
print(f"E0 = {E0:.10f}   ground weight in reference = {abs(ground@ref)**2:.7f}")
bench.print_results(rows)
for r in rows:
    mask = bench.hit_mask(data[r["method"]]["energy"], E0)
    assert mask.sum() == r["hits"]
show(bench.comparison_figure(rows))
''')
    if spin:
        add(r"""
## 4. Why can a singlet still give the wrong clock reading?

Write $H=(\mathbf S_0+\mathbf S_2)\cdot(\mathbf S_1+\mathbf S_3)$. Coupling the two sublattice spins to total spin zero gives energies $-2$ and $0$. Since the singlet covering has expectation $-1.5$, the ground weight is $3/4$. Spectroscopy preserves the singlet sector, so both peaks are accessible.

For $r$ odd independent readings a median misses low or high when a strict majority misses on that side. Sum the two disjoint binomial tails. Compare the change from nine to 25 readings with the cost of adding a clock qubit. At ten bits each circuit includes the two CNOTs of the reference, $8(2^{10}-1)$ controlled steps at 72 CNOTs each and 90 inverse-QFT CNOTs.
""")
        code('''
for label, psi in [("Singlet covering", ref), ("Plus-sign covering", abs(ref)), ("Neel", neel)]:
    print(f"{label:21s} ground weight {abs(ground @ psi)**2:.6f}")
for bits, r in [(10, 1), (10, 9), (10, 25), (11, 9)]:
    grid, probability = protocol.clock(bits)
    p = bench.median_hit_probability(grid, probability, E0, r)
    total = r * (2 + 72*8*(2**bits-1) + bits*(bits-1))
    print(f"{bits} bits  {r:2d} readings   predicted hit probability {p:.6f}   {total:12,d} CNOTs")
print("Medians at zero", np.count_nonzero(data["QPE"]["energy"] == 0))
print("Original search grids contain the exact ground energy", E0, "to roundoff.")
''')
    else:
        add(r"""
## 4. Why can smaller time steps give fewer clock hits?

In the reachable block the next energy lies above $6-2\sqrt2$ by interlacing. Other parts of the 36-state space have energies inside $[-3,-1]$. Check that the reference has negligible weight there.

For each symmetric splitting calculate the lowest signed eigenphase energy. This diagnostic uses the circuit, with no Trotter extrapolation or tuning of the clock origin. Evaluate the median probability from the inverse-QFT distribution using disjoint binomial tails. Compare the peak's distance from the nearest clock bin with its distance from the exact energy.
""")
        code('''
print("Energies in the search window and their reference weights")
for k in np.flatnonzero((levels >= -3) & (levels <= -1)):
    print(f"{levels[k]:12.8f}   {abs(vectors[:,k] @ ref)**2:.9f}")
print("Steps       digital E       bias       nearest bin     median hit probability")
for r in (4, 8, 16, 32):
    digital = lab.digital_check(name, r)
    grid, prob = protocol.clock(10, substeps=r)
    near = grid[np.argmin(abs(grid-digital))]
    hit = bench.median_hit_probability(grid, prob, E0)
    print(f"{r:4d}      {digital:11.7f}    {digital-E0:+.6f}    {near:12.8f}       {hit:.6f}")
print("QPE medians above 4", np.count_nonzero(data["QPE"]["energy"] > 4))
''')

    add(r"""
## 5. Build the ring in two ways

The ramp starts in the Néel product $|0101\rangle$ with $F=-\sum_i(-1)^i S_i^z$ and follows $(1-s)F+sH$. Growth starts in two singlets and follows $A+sB$. Both use $s(t)=\sin^2(\pi t/2T)$. Compare refining the step at fixed duration to extending the duration at fixed step size. Which path has to remove components with nonzero total spin?
""" if spin else r"""
## 5. Build the ring in two ways

The ramp begins in the free singlet and follows $K+sD$. Growth starts from two correlated dimers at $U=4$ and follows $K_A+sK_B+D$. For each dimer the symmetric separated and paired configurations have Hamiltonian $\left(\begin{smallmatrix}0&-2\\-2&4\end{smallmatrix}\right)$. Its lower eigenstate needs three CNOTs. Both paths use $s(t)=\sin^2(\pi t/2T)$.

Compare the fraction outside the three-dimensional reference block as well as the energy excess. Enforcing the block throughout growth would change the Hamiltonian path.
""")
    diag = ('''# Eigenvectors of S^2 in the six-dimensional sector. Build pair exchanges.
S2 = 3*np.eye(6)
for i in range(4):
    for j in range(i+1,4):
        P = np.zeros((6,6))
        for k, pair in enumerate(model.BASIS):
            flipped = tuple(sorted(j if x==i else i if x==j else x for x in pair))
            P[model.BASIS.index(flipped), k] = 1
        S2 += P - .5*np.eye(6)
spectrum, transform = np.linalg.eigh(S2)
basis = transform[:, abs(spectrum)<1e-9]
assert basis.shape[1] == 2''' if spin else '''basis = R
print("Dimer product ground weight", round(abs(ground @ model.seed())**2, 7))''')
    code(diag+'''
print("Path        T    steps      energy excess     infidelity     outside block")
for label, path in [("Ramp", model.ramp), ("Growth", model.growth)]:
    for T, steps in [(5,40), (5,80), (10,80), (20,160), (20,320)]:
        psi = path(T, steps)
        err, inf = lab.validate_state(name, psi)
        outside = np.linalg.norm(psi - basis @ (basis.T @ psi))**2
        print(f"{label:8s}  {T:2d}     {steps:3d}        {err:.8f}       {inf:.7f}     {outside:.3e}")
show(lab.path_figure())
''')
    if spin:
        add(r"""
## 6. Measure one layer of the variational circuit

Apply the odd bonds and then the even bonds. In the singlet sector either matching has eigenvalues $-3/2$ and $1/2$. The energy is sinusoidal in twice each angle. Three shifts determine that sinusoid. Start at $(0,\pi/4)$ and visit both coordinates for three sweeps at 256, 1,024 and 4,096 shots per setting.

A single four-sign string gives $(z_0+z_2)(z_1+z_3)/4$ in each basis. Add the sample means for $Z,X,Y$. We count two CNOTs for the singlet covering plus four three-CNOT exchange rotations. The exact angles below check reachability **after** the measured optimization.
""")
        code('''
alpha = np.arccos(1/3)/2
ideal = vqe.ansatz([alpha, np.pi/2-alpha])[0]
assert np.isclose(abs(ground @ ideal)**2, 1.)
v = data["VQE"]
errors, infidelities = lab.validate_state(name, v["states"])
assert v["training"] == 3 * 2 * 3 * sum(vqe.TRAINING_SCHEDULE)
assert v["cnots"] == 14 * (v["training"] + 3*bench.READOUT)
print(f"Training {v['training']:,}    fresh readout {3*bench.READOUT:,}   total CNOTs {v['cnots']:,}")
print(f"Mean pre-readout excess {errors.mean():.7f}   mean infidelity {infidelities.mean():.7f}")
print("Fresh estimates below E0", (v["energy"] < E0).sum())
''')
    else:
        add(r"""
## 6. Separate training and final readout

Apply $D,K,D,K$ from the free singlet. Two first-order ramp steps give initial coordinates $u=4\theta=(\pi/12,\pi/3,\pi/4,\pi/3)$. In the reachable block $K/4$ has eigenvalues $-1,0,1$ and $D/4$ has $0,1,2$. Fit a degree-two Fourier polynomial from five measured shifts of each coordinate. Search 513 points within $\pm\pi/2$ of the current coordinate.

Every energy evaluation measures $D$ in the site basis and $K_A,K_B$ in their respective bond bases. A kinetic readout needs four two-mode rotations. If an ansatz preparation costs $G$, one shot per setting costs $3G+16$ CNOTs. The maximum for one circuit is $G+8$.
""")
        code('''
v = data["VQE"]
errors, infidelities = lab.validate_state(name, v["states"])
training = 3*4*5*sum(vqe.TRAINING_SCHEDULE)
assert v["training"] == training
assert v["cnots"] == (training//3 + bench.READOUT) * (3*67 + 16)
print("Shots per setting by sweep", vqe.TRAINING_SCHEDULE)
print(f"Training {training:,}    fresh readout {3*bench.READOUT:,}   total CNOTs {v['cnots']:,}")
print(f"Mean pre-readout error {errors.mean():.7f}    median {np.median(errors):.7f}")
print(f"Mean state infidelity {infidelities.mean():.7f}    maximum error {errors.max():.7f}")
print("Fresh estimates below E0", (v["energy"] < E0).sum())
''')
        add(r"""
## 7. How accurate is an energy measurement on a perfect eigenstate?

The variance of $H$ is zero on its ground state. The three group measurements are made on independent copies. Their variances therefore **add**, with no covariance cancellation. For standard deviations $\sigma_i$ and counts $n_i$,
$$\mathrm{Var}(\widehat E)=\sum_i\frac{\sigma_i^2}{n_i}.$$
At fixed total preparations a Lagrange multiplier gives $n_i\propto\sigma_i$. This allocation minimizes the variance at fixed shot count. It can increase the CNOT count because the basis changes differ. Here we use exact variances to check the principle. An experimental allocation would also pay for pilot measurements.
""")
        code('''
from math import erf, sqrt
scores = [z for _, z in vqe.SETTINGS]
probs = [abs(rotation @ ground)**2 for rotation, _ in vqe.SETTINGS]
sigma = np.sqrt([p @ (z*z) - (p@z)**2 for p,z in zip(probs, scores)])
print("Group standard deviations", np.round(sigma, 6), " sum of variances", sigma@sigma)
assert np.isclose(sum(p@z for p,z in zip(probs,scores)), E0)
assert np.linalg.norm(H@ground - E0*ground) < 1e-12
rng = np.random.default_rng(73)
for n in (200_000, 800_000):
    se = np.linalg.norm(sigma)/np.sqrt(n)
    estimates = vqe.measure(np.tile(ground, (5000,1)), n, rng)
    print(f"{n:,} per setting   SE {se:.6f}   normal prediction {erf(.01/(sqrt(2)*se)):.4f}   "
          f"sampled {bench.hit_mask(estimates,E0).mean():.4f}")
allocated = np.rint(600_000*sigma/sigma.sum()).astype(int)
allocated[0] += 600_000 - allocated.sum()
for counts in (np.full(3,200_000), allocated):
    print(counts, "SE %.7f" % np.sqrt(np.sum(sigma**2/counts)),
          "CNOTs in readout rotations", 8*sum(counts[1:]))
''')

    add(r"""
## 7. Increase the duration and the number of readings

Repeat the whole experiment with a fresh seed. Extend both paths to $T=20$ with 160 slices, keeping $\Delta t=1/8$. Use a median of 25 clock readings. The other settings are unchanged. The two changes concern different methods, so the QPE cost is independent of the longer paths.
""" if spin else r"""
## 8. Change the budgets and run again

Use a fresh seed, 16 steps per spectral interval, $T=20$ with 160 slices on both paths and 800,000 final shots per setting. Keep nine QPE readings and the original training schedule. The path experiments change both duration and readout. The fixed-state calculations above show how to separate their effects.
""")
    code('''
second = lab.run(name, follow_up=True)
revised = lab.score(name, second)
bench.print_results(revised)
print()
print("Method    original hits   follow-up hits    total CNOT ratio    longest circuit")
for a,b in zip(rows, revised):
    print(f"{a['method']:8s}       {a['hits']:4d}           {b['hits']:4d}             "
          f"{b['cnots']/a['cnots']:5.2f}            {b['max_cnots']:9,d}")
''')
    add(r"""
### Does a selected setting work on fresh trials?

Here we tune a QPE repetition count on a **known test Hamiltonian**. Only the scorer uses the exact energy. Fix the original ten-bit grid and product formula. Try odd repetition counts in ascending order and stop at the first pilot fraction of at least $0.95$. Freeze that choice, including the clock origin. Evaluate it once on a separate random stream. Report the pilot expense separately from the cost of one new estimate.

The Wilson interval refers to the chosen setting on fresh trials. If the test disappoints, retain that result. Choosing again on the same test data would make them part of the tuning process.
""")
    code('''
pilot_seed, test_seed = np.random.SeedSequence(bench.SEED + 100).spawn(2)
pilot, test = np.random.default_rng(pilot_seed), np.random.default_rng(test_seed)
trials = 1000
pilot_preps = 0
for r in range(1, 32, 2):
    trial = protocol.qpe(trials, pilot, repeats=r)
    pilot_preps += trials*trial["shots"]
    fraction = bench.hit_mask(trial["energy"], E0).mean()
    if fraction >= bench.TARGET:
        held = protocol.qpe(trials, test, repeats=r)
        hits = bench.hit_mask(held["energy"], E0).sum()
        low, high = bench.wilson(hits, trials)
        gates = model.REF_CNOT*r + model.CONTROLLED_CNOT*held["steps"] + held["qft_cnots"]
        print(f"Frozen repetitions {r}, pilot {fraction:.3f}, test {hits/trials:.3f}")
        print(f"Test 95% interval [{low:.4f}, {high:.4f}], CNOTs per new estimate {gates:,}")
        print(f"Pilot preparations {pilot_preps:,}, test preparations {r*trials:,}")
        break
else:
    print(f"No pilot setting qualified in {pilot_preps:,} preparations.")
''')
    add(r"""
## Compare all four Hamiltonians

Regenerate the pairing and Lipkin results as well as the other ring. Each column uses a specified protocol and the same absolute tolerance in that model's units. Comparing absolute energy errors across different Hamiltonians does not normalize their spectral widths. A measured fraction of 100% in 1,000 trials still allows future failures.

Try a different single-circuit limit. How many of the successful settings in the current model survive? For a cost comparison keep every trial, even an energy far outside the search window.
""")
    code('''
other = "Hubbard" if name == "Heisenberg" else "Heisenberg"
original = lab.previous_rows()
original[name], original[other] = rows, lab.score(other, lab.run(other))
follow = {name: revised, other: lab.score(other, lab.run(other, follow_up=True))}
show(lab.hit_figure(original, follow))
cap = 10_000
for setting, table in [("Original", rows), ("Follow-up", revised)]:
    allowed = [r["method"] for r in table if r["max_cnots"] <= cap and r["success"] >= bench.TARGET]
    print(setting, "eligible under the circuit limit", allowed)
''')
    add(r"""
**Exercise 16.** At fixed ten-bit resolution, find the smallest odd number of independent readings for which the predicted median succeeds with probability at least 95%. Test that choice with a fresh seed. Compare its CNOT count and tail errors with those of VQE. Try a half-bin shift before generalizing your conclusion.
""" if spin else r"""
**Exercise 17.** Keep $T=5$ and increase only the final readout. Then keep the original readout and extend only the preparation. Compare the ramp and growth hit fractions. Explain why the warm start used by the variational calculation has a different cost from growth. Check how a smaller time step shifts the peak relative to the clock grid.
""")
    code('''
# Optional. Enable the lines you want and run again.
# trial = lab.run(name, seed=77, repeats=15)  # or readout=800_000
# bench.print_results(lab.score(name, trial))
# bench.write_csv(rows, name.lower()+"_original_results.csv")
# bench.write_trials(data, name.lower()+"_original_trials.csv", H)
''')
    nb.validate(book)
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    folder = parser.parse_args().destination
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("Heisenberg", "Hubbard"):
        nb.write(laboratory(name), folder / (name.lower()+"_comparison.ipynb"))
