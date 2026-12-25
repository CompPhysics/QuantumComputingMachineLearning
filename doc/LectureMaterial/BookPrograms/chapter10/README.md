# BookPrograms/chapter10 — The Quantum Approximate Optimization Algorithm

| Program | What it computes | Runtime |
|---|---|---|
| `qubo.py` | `QUBO` (builders `maxcut`, `portfolio`; `to_ising`) and `Ising` (energies of all bit strings, Pauli terms, brute-force ground state); checks Table 10-qubo and the ring. | <1 s |
| `qaoa.py` | `QAOA`: the depth-p state on the simulator (phases + Hadamard transforms), energy, probabilities, samples, the finite-difference / global-shift / per-term parameter-shift gradients, BFGS and gradient-descent optimization with restarts and warm start, gate count; checks the one-edge closed form and the gradient rules. | 1 s |
| `maxcut.py` | Ring C4 and the six-vertex graph: Table 10-ring, the ring closed form, figures `ring`, `gradients`. | ~1 min |
| `double_well.py` | Two electrons in a double quantum dot: exchange spectrum, closed-form landscape, figures `dwlandscape`, `dwprobs`, sampled readouts, p = 1-3. | 5 s |
| `portfolio.py` | Mean-variance portfolio selection on synthetic and S&P data (`sp500_weekly.csv`): Tables 10-portfolio, 10-portfolioqaoa, 3-penalty; figures `sp500data`, `portfolio`, `thermal`. | ~40 s |
| `clustering.py` | Two-way clustering as weighted MaxCut on eight points; figure `clustering`. | 10 s |
| `sp500_weekly.csv` | 164 undated rows for AAPL, MSFT, AMZN and GOOG. The header cites `qaoa_finance.ipynb`. Its dates cannot be confirmed from the 163 intervals. Annualizing assumes 52 intervals per year. | data |

Import order: `qubo` <- `qaoa` <- `maxcut`, `double_well`, `portfolio`, `clustering`. Sign convention: QAOA minimises <H_C>; for MaxCut H_C = -(1/2) sum w_ij (I - Z_i Z_j), so the one-edge optimum is at gamma = 3pi/2, beta = pi/8. Mirrors the chapter's closing `Programs for this chapter` list.
