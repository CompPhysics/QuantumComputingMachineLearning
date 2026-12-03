# Programs for Chapter 4, Hamiltonian Simulation and Time Evolution

The authoritative prose is `../../chapter4.tex`; the notebook `../../Notebooks/chapter4/chapter4.ipynb` is generated from that file and these programs. Every number, table and figure of the chapter is produced here. The programs need only NumPy and matplotlib and use the shared modules of `../common` (`gates`, `statevector`, `circuit`, `pauli`, `models`, `bookplot`) and `mapped_models.py` and `pauli_circuits.py` of Chapter 3. Figures are saved in `../../BookFigures/chapter4/`.

| Program | Purpose | Tables and figures | Runtime |
|---|---|---|---|
| `product_formulas.py` | Class `ProductFormula` (first order, Strang, Suzuki orders 4, 6, ...), commutator bounds `bound_first` and `bound_second`, `effective_hamiltonian`, the Ising and Heisenberg chains as lists of terms (`ising_terms`, `heisenberg_terms`); errors, cost at fixed accuracy and the effective Hamiltonian of a step for the Ising chain | Tables 4.1–4.3, Fig. 4.1 | 3 s |
| `lattice_dynamics.py` | Quench of the Ising chain from the ferromagnetic state (magnetization, Loschmidt echo, energy); Heisenberg chain from the Néel state in the even–odd and the Pauli splitting with the conservation of S^z; long-time energy error | Tables 4.4, 4.5, Fig. 4.2 | 3 s |
| `bond_circuits.py` | Two-CNOT `zz_rotation`, three-CNOT `xyz_rotation` for exp(−i(aXX+bYY+cZZ)), the partial-SWAP identity; `ising_circuit` and `heisenberg_circuit` checked against the matrices of `ProductFormula`; gate, CNOT and depth counts | Table 4.6 (Fig. 4.3 is TikZ) | 1 s |
| `time_series.py` | Hadamard test for the Loschmidt amplitude, windowed Fourier sum with exact, sampled (1000 shots) and Trotterized amplitudes for the Lipkin model on four qubits | Table 4.7, Fig. 4.5 (Fig. 4.4 is TikZ) | 2 s |
| `adiabatic.py` | Pairing model as H0 + sV, midpoint rule for the time-ordered exponential, linear and sin² schedules, the Trotterized circuit with its CNOT count | Tables 4.8, 4.9, Fig. 4.6 | 6 s |
| `imaginary_time.py` | Imaginary-time evolution, one-ancilla dilation and success probability, product formulas in imaginary time, amplification of components outside a symmetry sector | Tables 4.10, 4.11, Fig. 4.7 | 1 s |

`product_formulas.py` is imported by `lattice_dynamics.py`, `bond_circuits.py` and `time_series.py`; `adiabatic.py` is imported by `imaginary_time.py`. Each program asserts what it prints (the bounds hold, the circuits equal the matrices up to a phase, the orders of convergence).

Run from this directory, for example:

```sh
python3 product_formulas.py
python3 lattice_dynamics.py
```

From `doc/Book/BookFYS5419`, regenerate the notebook with:

```sh
python3 BookPrograms/tex_to_notebook.py Notebooks 4
```
