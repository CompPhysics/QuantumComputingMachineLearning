# Programs for Chapter 4, Hamiltonian Simulation and Time Evolution

The authoritative prose is `../../chapter4.tex`; the notebook `../../Notebooks/chapter4/chapter4.ipynb` is generated from that file and these programs. Every number, table and figure of the chapter is produced here. The programs need only NumPy and matplotlib and use the shared modules of `../common` (`gates`, `statevector`, `circuit`, `pauli`, `models`, `bookplot`) and `mapped_models.py` and `pauli_circuits.py` of Chapter 3. Figures are saved in `../../BookFigures/chapter4/`.

On 25 December 2026 the chapter was brought in line with chapter 5 of the quantum-computing book (`../../../chapter5.tex`, programs in `../../../BookPrograms/chapter5/`): the section on the pictures of time evolution (`pictures.py`) and the section on the Magnus expansion behind the section on imaginary time (`magnus.py`, `magnus_qubit.py`, `magnus_protocols.py`). The ten programs are those of the book apart from the chapter numbers in the docstrings and the figure folder; the section numbers in the docstrings follow the new order.

| Program | Purpose | Tables and figures | Runtime |
|---|---|---|---|
| `pictures.py` | Schrödinger, Heisenberg and interaction pictures for the pairing model (two-pair sector): `interaction_picture`, `heisenberg_picture`, `interaction_propagator` with its group properties and equation of motion; the bond form of V_I(t) on the qubits; the Dyson series (`dyson_terms`) with its truncation error and loss of unitarity, and the number of terms in the two pictures; adiabatic switching exp(−ε|t|) (`switch_on`) with the divergent phase and the Gell-Mann–Low energy shift | Tables 4.1, 4.2, Fig. 4.1 | 10 s |
| `product_formulas.py` | Class `ProductFormula` (first order, Strang, Suzuki orders 4, 6, ...), commutator bounds `bound_first` and `bound_second`, `effective_hamiltonian`, the Ising and Heisenberg chains as lists of terms (`ising_terms`, `heisenberg_terms`); errors, cost at fixed accuracy and the effective Hamiltonian of a step for the Ising chain | Tables 4.3–4.5, Fig. 4.2 | 3 s |
| `lattice_dynamics.py` | Quench of the Ising chain from the ferromagnetic state (magnetization, Loschmidt echo, energy); Heisenberg chain from the Néel state in the even–odd and the Pauli splitting with the conservation of S^z; long-time energy error | Tables 4.6, 4.7, Fig. 4.3 | 3 s |
| `bond_circuits.py` | Two-CNOT `zz_rotation`, three-CNOT `xyz_rotation` for exp(−i(aXX+bYY+cZZ)), the partial-SWAP identity; `ising_circuit` and `heisenberg_circuit` checked against the matrices of `ProductFormula`; gate, CNOT and depth counts | Table 4.8 (Fig. 4.4 is TikZ) | 1 s |
| `time_series.py` | Hadamard test for the Loschmidt amplitude, windowed Fourier sum with exact, sampled (1000 shots) and Trotterized amplitudes for the Lipkin model on four qubits, ranking observed peaks by height and testing side lobes on a single spectral line | Table 4.9, Fig. 4.6 (Fig. 4.5 is TikZ) | 2 s |
| `adiabatic.py` | Pairing model as H0 + sV, midpoint rule for the time-ordered exponential, linear and sin² schedules, the Trotterized circuit with its CNOT count | Tables 4.10, 4.11, Fig. 4.7 | 6 s |
| `magnus.py` | Magnus expansion for H(t) = K0 + f(t) K1 (class `DrivenModel`; `pairing_ramp`, `driven_lipkin`): the series Ω1, Ω2, Ω3 on one interval and its convergence (`magnus_series`); the integrators `midpoint`, `magnus4` (one commutator) and `cf4` (commutator-free) with exact exponentials and, through `evolve(model, rule, r, order)`, with the product formulas S2 and S4; the commutator i[K0, K1] on a bond as a z rotation of the interaction; CNOT counts; the Trotter step of the Ising chain as a Magnus series | Tables 4.14, 4.16, 4.18, Fig. 4.9 | 15 s |
| `magnus_qubit.py` | The Magnus expansion on one qubit, against closed formulas: two pulses in both orders, H(t) = f(t) H0, the linear test H = Z + tX, the series as the logarithm of the Dyson series, and the circularly driven qubit (class `DrivenQubit`) with its exact propagator and rotating frame; `step` and `integrate` are the three integrators for a general H(t) | Table 4.15, Fig. 4.10 | 5 s |
| `magnus_protocols.py` | The two protocols with T = 2 (`pairing_protocol`, `lipkin_protocol`) and their controls; integrators with exact exponentials in the Schrödinger and the interaction picture (class `InteractionPicture`); circuits of single Pauli rotations (class `PauliCompiler`: lexicographic strings, S2 and S4, rotation and CNOT counts) with the error budget, leakage and observables; the same with bond gates and in the interaction picture; smallest number of intervals for an error of 1e-4 | Tables 4.19–4.21, Fig. 4.11 | 30 s |
| `imaginary_time.py` | Imaginary-time evolution, one-ancilla dilation and success probability, product formulas in imaginary time, amplification of components outside a symmetry sector | Tables 4.12, 4.13, Fig. 4.8 | 1 s |

`product_formulas.py` is imported by all other programs; `adiabatic.py` is imported by `pictures.py`, `magnus.py`, `magnus_protocols.py` and `imaginary_time.py`; `magnus.py` by `magnus_qubit.py` and `magnus_protocols.py`, and `magnus_qubit.py` by `magnus_protocols.py`. `magnus_protocols.py` asserts the numbers of the Magnus project it follows (errors in time at m = 4, and intervals, errors, CNOT counts and leakage of its cost table). Each program asserts what it prints (the bounds hold, the circuits equal the matrices up to a phase, the orders of convergence).

Run from this directory, for example:

```sh
python3 product_formulas.py
python3 lattice_dynamics.py
```

From `doc/Book/BookFYS5419`, regenerate the notebook with:

```sh
python3 BookPrograms/tex_to_notebook.py Notebooks 4
```
