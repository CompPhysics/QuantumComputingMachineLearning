# Appendix B programs: numerical linear algebra behind the chapters

The programs of Appendix B (*Mathematical Background and Reference*, `appendix2.tex`). They produce every number, table and figure of the appendix, need only NumPy (matplotlib for the one figure) and take their test matrices from the shared modules of the other chapters: the pairing and Heisenberg models of `common/models.py`, the Pauli sums of chapters 3 and 5, the discretized second derivative of the HHL section of chapter 5. They are the programs of `doc/Book/BookPrograms/appendixB` (the quantum-computing book) with the notes' path bootstrap and chapter numbers; the output is identical apart from timings.

| Program | Section | Purpose | Runtime |
|---|---|---|---:|
| `matrix_norms.py` | B.2 | Spectral, Frobenius and trace norm from the singular values; Hilbert-Schmidt orthogonality of Pauli strings; `sqrt(sum c^2) <= ‖H‖ <= sum |c|` for the four models of `tab:5-models`; `‖exp(-iAt) - exp(-iBt)‖ <= t‖A - B‖`; the condition number of the Poisson matrix | 2 s |
| `linear_solvers.py` | B.3 | `LUSolver` (partial pivoting), `thomas` (tridiagonal, O(n)), `conjugate_gradient` (matrix-free); Table B.2: iterations against `sqrt(kappa)` | 1 s |
| `dense_eigensolver.py` | B.4, B.5 | `householder_tridiagonalize`, `tridiagonal_ql`, `eigh_dense` against `numpy.linalg.eigh`; checks of Weyl's inequality, Cauchy interlacing and the residual bound; Table B.3: memory and time of a dense diagonalization | 5 s |
| `krylov.py` | B.6 | `power_method`, class `Lanczos` (with and without reorthogonalization, Ritz residuals); pairing model with 12 levels and 6 pairs (dimension 924); Table B.4, Fig. B.1 | 4 s |
| `svd_tools.py` | B.7 | SVD against the eigenvalues of `X†X`, `pseudoinverse`, `truncate` (Eckart-Young) on the ground state of the 12-site Heisenberg chain; Table B.5 | 1 s |
| `subspace_diagonalization.py` | B.7.3 | `CanonicalOrthogonalization` for `H c = E S c`; quantum subspace (Krylov) diagonalization of the pairing model in the basis `exp(-iHk dt)|ref>` with Gaussian noise on the matrix elements; Table B.6 | 1 s |

Notes

- The pairing model is in the convention of the notes, Eq. (3.29): `PairingModel(L, g).seniority_zero_matrix(n_pairs)` with `xi = 1`. Twelve levels and six pairs at `g = 1` give `E_0 = 24.8391727485`.
- The times of Table B.3 are extrapolated with `n^3` from `numpy.linalg.eigh` at `n = 2000` and depend on the machine; the memory column does not.
- `subspace_diagonalization.py` builds `S_kl` and `H_kl` from the exact spectrum (no circuit is simulated); the noise model is a Hermitian Gaussian matrix of standard deviation `eta` on `S` and `eta |E_0|` on `H`, 200 samples with a fixed seed. Thresholds are relative to the largest eigenvalue of `S`.
- `linalg.tex` in `doc/Book/BookFYS5419` (a copy of the one in `doc/Book`) is the source chapter of the many-body text from which the appendix was condensed; its own programs (`spectral.py`, the Gaussian-basis example, splines, integral equations) were not carried over.
