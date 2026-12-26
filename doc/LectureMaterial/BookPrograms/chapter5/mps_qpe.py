"""Chapter 5.6.4. From a DMRG sweep to a finite phase-estimation clock.

The input to phase estimation is the output of a preparation circuit.
Small-sector diagonalization supplies a benchmark, never the trial tensors.
All four Hamiltonians, time choices and bit orders match qpe_models.py.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here)] + [str(here.parent / p) for p in ("chapter3", "common")]
from circuit import Circuit
from dmrg_models import make_model
from dmrg import solve
from dmrg_examples import CAPS
from mps_tools import to_vector
from orbital_order import spin_order, reorder_state
from pauli_circuits import gate_counts, trotter_step
from phase_estimation import choose_time, dirichlet_probability, phase_to_energy
from qpe_models import book_models, split_identity, run_qpe
from qft import positive_int
from mps_preparation import run_preparation

# In the Hubbard ket the up orbitals precede the down orbitals.
BITS = dict(lipkin="0000", pairing="1100", heisenberg="0101", hubbard="10100101")


@dataclass
class Trial:
    name: str
    chi: object                 # None denotes the directly loaded determinant
    psi: np.ndarray            # physical output, in the Chapter 5 wire order
    H: object                  # full Pauli sum, including the identity
    E0: float
    energy: float
    overlap: float             # probability in the ground space of the sector
    gap: float
    bond: int
    work: int                  # virtual wires, returned to zero
    cnots: int
    leakage: float             # probability of virtual register != 0
    sweeps: int
    converged: bool
    circuit: Circuit


@lru_cache(maxsize=1)
def _models():
    """Use the same maps and couplings as the earlier model tables."""
    return dict(zip(("lipkin", "pairing", "hubbard", "heisenberg"), book_models()))


@lru_cache(maxsize=4)
def spectrum(name):
    """Energies and full-space columns in the chosen symmetry sector only."""
    if name not in BITS:
        raise ValueError("Choose lipkin, pairing, heisenberg or hubbard")
    _, H, e0, _, _ = _models()[name]
    bits = np.indices((2,) * H.n).reshape(H.n, -1)
    if name == "lipkin":
        keep = bits.sum(axis=0) % 2 == 0
    elif name == "hubbard":
        keep = (bits[:4].sum(axis=0) == 2) & (bits[4:].sum(axis=0) == 2)
    else:
        keep = bits.sum(axis=0) == 2
    matrix = H.matrix()
    if np.linalg.norm(matrix[~keep][:, keep]) > 1e-11:
        raise ArithmeticError("Selected sector is not invariant")
    energies, vectors = np.linalg.eigh(matrix[keep][:, keep])
    basis = np.zeros((len(keep), len(energies)), complex)
    basis[keep] = vectors
    if abs(energies[0] - e0) > 1e-10:
        raise ArithmeticError("Sector ground energy differs from the Chapter 5 benchmark")
    energies.setflags(write=False)
    basis.setflags(write=False)
    return energies, basis


def _ground(energies):
    return abs(energies - energies[0]) < 1e-10


def _load(bits):
    circuit = Circuit(len(bits))
    for i, bit in enumerate(bits):
        if bit == "1":
            circuit.x(i)
    return circuit, circuit.run().psi


def trial(name, chi=None):
    """Prepare the reference (chi=None) or a fresh two-site DMRG solution.

    Even chi=1 runs a variational sweep. It can select a different product
    than the reference. The Hubbard MPS is prepared in site order, followed
    by the fermionic permutation to spin order. A direct reference needs
    only X gates in the final order.
    """
    model = make_model(name)
    if chi is None:
        circuit, psi = _load(BITS[name])
        bond, leak, sweeps, converged = 1, 0., 0, False
    else:
        result = solve(model, chi)
        bond = max(A.shape[2] for A in result.cores)
        sweeps, converged = len(result.energies), result.converged
        check = to_vector(result.cores)
        if name == "hubbard":
            check = reorder_state(check, spin_order(model.L))
        if bond == 1:
            # In these charge sectors every rank-one solution is a single
            # bit string. Load it in the final order, up to a global sign.
            bits = format(int(abs(check).argmax()), f"0{len(BITS[name])}b")
            circuit, psi = _load(bits)
            leak = 0.
        else:
            circuit, psi, leak = run_preparation(result.cores, spin_major=(name == "hubbard"))
        if leak > 1e-18 or abs(abs(np.vdot(check, psi)) - 1) > 1e-10:
            raise ArithmeticError("Preparation or virtual-register reset failed")

    # Score only after preparing. A sector check also catches many ordering errors.
    _, H, _, _, _ = _models()[name]
    E, V = spectrum(name)
    weights = abs(V.conj().T @ psi)**2
    if abs(weights.sum() - 1) > 1e-10:
        raise ArithmeticError("State outside the computational sector")
    weights /= weights.sum()
    ground = _ground(E)
    w0 = float(weights[ground].sum())
    gap = float(E[~ground][0] - E[0])
    energy = float(E @ weights)
    if chi is not None and abs(energy-result.energy) > 1e-10:
        raise ArithmeticError("MPO and spin-register expectations differ")
    return Trial(name, chi, psi, H, float(E[0]), energy, w0, gap, bond, circuit.n-H.n,
                 gate_counts(circuit)[1], leak, sweeps, converged, circuit)


def runs_needed(p, failure=.05):
    """Independent preparations for >=1 accepted reading with the stated confidence."""
    if not 0 <= p <= 1 or not 0 < failure < 1:
        raise ValueError("Need 0 <= p <= 1 and 0 < failure < 1")
    if p == 0:
        return math.inf
    if p >= 1-failure:
        return 1
    # Avoid spuriously rounding an integer threshold up by one shot.
    ratio = math.log(failure) / math.log1p(-p)
    closest = round(ratio)
    if math.isclose(ratio, closest, abs_tol=0., rel_tol=2.e-15):
        return max(1, closest)
    return math.ceil(ratio)


def clock(tr, m, *, origin_shift=0.):
    """Return the signed energy grid, histogram, and joint ground contribution.

    Each energy contributes its own normalized Dirichlet distribution. This
    calculation is equivalent to tracing out the system after the inverse QFT.
    It makes no random draws. The ground contribution uses a projector, so
    phases or rotations inside a degenerate eigenspace cannot affect it.
    The optional shift, in energy units, moves both the evolution reference
    and the decoded grid at fixed evolution time and clock size.
    """
    m = positive_int(m, "m")
    if m > 16:
        raise ValueError("Use at most 16 clock qubits for the teaching histograms")
    E, V = spectrum(tr.name)
    hI, _ = split_identity(tr.H)
    t = choose_time(tr.H)
    if not isinstance(origin_shift, (int, float, np.integer, np.floating)) or not np.isfinite(origin_shift):
        raise ValueError("origin_shift must be a finite real energy")
    origin = hI + origin_shift
    if np.max(np.abs(E-origin))*t >= np.pi:
        raise ValueError("shift aliases energies in the selected sector")
    k = np.arange(2**m)
    grid = origin + phase_to_energy(k, m, t)
    phases = -(E-origin)*t/(2*np.pi)
    weights = abs(V.conj().T @ tr.psi)**2
    kernel = dirichlet_probability(phases[:, None], m, k)
    joint = weights[:, None] * kernel
    total = joint.sum()
    if abs(total-1) > 1e-10:
        raise ArithmeticError("Missing probability in the clock")
    joint /= total
    return grid, joint.sum(axis=0), joint[_ground(E)].sum(axis=0)


def analyse(tr, m=8, tolerance=None, *, origin_shift=0.):
    """Score the bin nearest E0 or all bins within an absolute energy tolerance.

    E0 labels a benchmark, not a rule for locating an unknown ground energy.
    For an empty window the mean wait is infinite and fidelity undefined.
    """
    grid, p, good = clock(tr, m, origin_shift=origin_shift)
    k = int(np.argmin(abs(grid-tr.E0)))
    if tolerance is None:
        accept = np.arange(len(p)) == k
    else:
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Energy tolerance must be finite and nonnegative")
        accept = abs(grid-tr.E0) <= tolerance
    probability = min(1., float(p[accept].sum()))
    joint = min(probability, float(good[accept].sum()))
    wait = 1/probability if probability else math.inf
    return dict(model=tr.name, chi="ref" if tr.chi is None else tr.chi,
                bond=tr.bond, work=tr.work, prep_cnot=tr.cnots, sweeps=tr.sweeps,
                energy=tr.energy, E0=tr.E0, gap=tr.gap, overlap=tr.overlap,
                m=m, spacing=2*np.pi/(choose_time(tr.H)*len(grid)),
                bin=k, bin_energy=float(grid[k]), mode=int(p.argmax()),
                tolerance="nearest" if tolerance is None else tolerance,
                bins=int(accept.sum()), probability=probability, joint=joint,
                fidelity=joint/probability if probability else math.nan,
                mean_runs=wait, runs95=runs_needed(probability),
                calls=len(grid)-1, expected_calls=(len(grid)-1)*wait)


def cost(row, clock_cnot):
    """Expected CNOTs up to the first accepted outcome for a fixed circuit model."""
    if not np.isfinite(clock_cnot) or clock_cnot < 0:
        raise ValueError("Supply a nonnegative finite CNOT cost")
    if row["probability"] == 0:
        return math.inf
    return (row["prep_cnot"]+clock_cnot)/row["probability"]


def heisenberg_step(tr, r, m=8):
    """First-order controlled simulation in the order of Table 5.8.

    Compare the target bin defined by H with the mode of the actual clock
    for U_r. Conditional fidelity always refers to the true sector ground
    space, including when the approximate evolution leaks out of the sector.
    """
    if tr.name != "heisenberg":
        raise ValueError("This worked example is the four-spin Heisenberg ring")
    r = positive_int(r, "r")
    m = positive_int(m, "m")
    if m > 10:
        raise ValueError("Use at most 10 bits for explicit controlled matrices")
    _, Ht = split_identity(tr.H)
    step = trotter_step(Ht, choose_time(tr.H)/r, order=1)
    Ur = np.linalg.matrix_power(step.unitary(), r)
    qpe = run_qpe(tr.H, tr.psi, m, U=Ur)
    k = int(np.argmin(abs(qpe.E-tr.E0)))
    p = float(qpe.distribution()[k])
    E, V = spectrum(tr.name)
    f = float(np.linalg.norm(V[:, _ground(E)].conj().T @ qpe.collapse(k))**2) if p > 1e-26 else math.nan
    mode = qpe.estimate()[0]
    # Two extra CNOTs for control of each Rz. The m-bit inverse QFT
    # includes the swaps (3 CNOTs each) and controlled phases (2 each).
    controls = gate_counts(step)[1] + 2*len(Ht.terms)
    clock_cnot = (2**m-1)*r*controls + m*(m-1) + 3*(m//2)
    return dict(chi="ref" if tr.chi is None else tr.chi, r=r, m=m, bin=k,
                mode=mode, modal_energy=float(qpe.E[mode]), probability=p, fidelity=f,
                prep_cnot=tr.cnots, clock_cnot=clock_cnot,
                expected_cnot=(tr.cnots+clock_cnot)/p if p else math.inf)
