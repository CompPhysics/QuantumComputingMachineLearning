"""Section 7.7.8. From coarse DMRG states to four small quantum registers.

Use the Chapter 3 solver at both resolutions, the Chapter 5 MPS loader and
the Chapter 7 time steps. The two paths start from the very same vector.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/d) for d in ("chapter7", "chapter6", "chapter5",
                                       "chapter3", "common")]
import lipkin_dynamics as lipkin
import pairing_dynamics as pairing
import heisenberg_model as heisenberg
import hubbard_model as hubbard
from rodeo_checks import count, state
from dmrg import solve
from dmrg_models import make_model, matrix
from mps_preparation import run_preparation
from mps_projector import projector_cnots
from mps_tools import to_vector
from mps_vqe import CAPS, Correction, fit, trial
from orbital_order import reorder_state, spin_order
from pauli_circuits import gate_counts
from refinement import ResolutionRefinement

MODELS = dict(lipkin=lipkin, pairing=pairing, heisenberg=heisenberg, hubbard=hubbard)
SEED_CAPS = dict(lipkin=2, pairing=2, heisenberg=2, hubbard=4)


def indices(name):
    """Chapter 7 sector index -> computational basis index, wire 0 first."""
    two = [sum(8 >> j for j in pair) for pair in pairing.BASIS]
    if name == "lipkin":
        return np.arange(16)  # keep the full register, including all total-spin sectors
    if name == "hubbard":
        return np.array([16*i+j for i in two for j in two])
    if name in ("heisenberg", "pairing"):
        return np.array(two)
    raise ValueError("Unknown model")


def restrict(name, psi):
    n = 8 if name == "hubbard" else 4
    return state(state(psi, 2**n)[indices(name)], len(MODELS[name].H))


def expand(name, a):
    """Embed a vector or matrix of columns on the physical wires."""
    a = np.asarray(a)
    x = np.zeros((256 if name == "hubbard" else 16,) + a.shape[1:], dtype=a.dtype)
    x[indices(name)] = a
    return x


@dataclass
class Input:
    name: str
    route: str
    psi: np.ndarray
    cnot: int
    chi: int = 0
    sweeps: int = 0
    work: int = 0
    training: int = 0  # exact energy evaluations, outside repeated preparation


@lru_cache(None)
def direct(name, chi=None, vqe=False):
    """Load a product or fine MPS, optionally repeat the Chapter 6 fit once."""
    tr = trial(name, chi)
    x = indices(name)
    assert np.allclose(tr.H.matrix()[np.ix_(x, x)], MODELS[name].H)
    psi, cnots, training = tr.psi, tr.cnots, 0
    if vqe:
        ans = Correction(tr)
        result = fit(ans)
        psi, training = result.psi, result.evaluations
        cnots = gate_counts(ans.circuit(result.theta))[1]
    label = ("product" if chi is None else "MPS") + ("+VQE" if vqe else "")
    return Input(name, label, restrict(name, psi), cnots, chi or 0, tr.sweeps, tr.work, training)


def coarse_model(name):
    """Coarse MPO and allowed indices in site order.

    For pairing, contract the fourth site with <0| and |0>. This keeps
    both pairs on three levels, a nontrivial alternative to the filled
    two-level example. The last MPO bond is closed after this contraction.
    """
    if name == "pairing":
        fine = make_model(name)
        W = fine.mpo
        tail = np.einsum("abst,bc->acst", W[2], W[3][:, :, 0, 0])
        return replace(fine, mpo=W[:2]+[tail], start=[1, 1, 0]), [6, 5, 3]
    if name == "lipkin":
        return make_model(name, L=2), [0, 3]
    if name == "heisenberg":
        return make_model(name, L=2), [1, 2]
    if name == "hubbard":
        # |up down,0>, |up,down>, |down,up>, |0,up down>
        return make_model(name, L=2), [12, 9, 6, 3]
    raise ValueError("Unknown model")


def _new_sites(name):
    """Hold the appended state fixed when varying the cap on the old block."""
    if name in ("heisenberg", "hubbard"):
        return solve(make_model(name, L=2), SEED_CAPS[name]).cores
    return [np.array([1., 0.]).reshape(1, 2, 1) for _ in range(2 if name == "lipkin" else 1)]


def _embedding(name, coarse, allowed, added):
    basis = np.eye(coarse.d**coarse.L)[allowed]
    out = []
    for v in basis:
        ket = np.kron(v, to_vector(added))
        if name == "hubbard":
            ket = reorder_state(ket, spin_order(4))
        out.append(restrict(name, ket).real)
    return np.column_stack(out)


def _pairing_step(dt, s):
    """Grow from three occupied-or-available levels by adding level 3."""
    strengths = np.array([1., 1., 1., s])
    diag = [2*(i+j)-.5*(strengths[i]+strengths[j]) for i, j in pairing.BASIS]
    D = np.diag(np.exp(-.5j*dt*np.array(diag)))
    gates = []
    for layer, bonds in zip(pairing._MATCHINGS, pairing._BONDS):
        h = dt if len(gates) == 2 else dt/2
        a, b = [pairing._rotation(A, h*(s if 3 in edge else 1.)/2)
                for A, edge in zip(bonds, layer)]
        gates.append(a @ b)
    A, B, C = gates
    return D @ A @ B @ C @ B @ A @ D


def growth_step(name, dt, s):
    if name == "pairing":
        return _pairing_step(dt, s)
    return MODELS[name]._strang(dt, 1., s)


def growth_start(name):
    """Decoupled-block Hamiltonian before turning on the links."""
    if name == "lipkin":
        H = np.diag(lipkin._FIELD)
        flip, coeff = lipkin._bond(0, 1)
        H[flip, np.arange(16)] += coeff
        return H
    if name == "pairing":
        diag = [2*(i+j)-.5*(1+(j != 3)) for i, j in pairing.BASIS]
        return np.diag(diag)-.5*sum(pairing._transfer(i, j) for i, j in ((0, 1), (0, 2), (1, 2)))
    if name == "heisenberg":
        return heisenberg.EVEN
    if name == "hubbard":
        return hubbard.K_EVEN + hubbard.D
    raise ValueError("Unknown model")


class Paths:
    """Same DMRG output and same smooth schedule for refinement and growth."""

    def __init__(self, name, chi=None, buffer=1.):
        self.name = name
        self.model = MODELS[name]
        self.n = 8 if name == "hubbard" else 4
        chi = SEED_CAPS[name] if chi is None else chi
        low, allowed = coarse_model(name)
        solved = solve(low, chi)
        Hlow = matrix(low.mpo)[np.ix_(allowed, allowed)]
        vector = to_vector(solved.cores)[allowed]
        extra = _new_sites(name)
        P = _embedding(name, low, allowed, extra)
        w, v = np.linalg.eigh(Hlow)
        # Fix the path while varying the cap. Exact coarse E0 is a design input.
        self.ref = ResolutionRefinement(Hlow, self.model.H, P, vector, E_low=w[0], buffer=buffer)
        self.residual = np.linalg.norm(Hlow @ vector - np.vdot(vector, Hlow @ vector)*vector)
        self.columns = P @ v
        self.values = w-self.ref.mu
        self.A_cost = projector_cnots(self.n, len(w))
        self.start = growth_start(name)
        circ, full, leak = run_preparation(solved.cores+extra, spin_major=(name == "hubbard"))
        psi = restrict(name, full)
        assert abs(abs(np.vdot(self.ref.phi0, psi))-1) < 1.e-10 and leak < 1.e-18
        self.seed = Input(name, "seed", psi, gate_counts(circ)[1], chi,
                          len(solved.energies), circ.n-self.n)

    def projected(self, psi, duration):
        """Apply exp(-i duration A), leaving the orthogonal complement unchanged."""
        return psi + self.columns @ (np.expm1(-1j*duration*self.values)*(self.columns.T @ psi))

    def evolve(self, route, T=5., slices=40, exact=False):
        """Midpoint slices. 'exact' diagonalizes each slice and has no gate price."""
        if route not in ("refine", "grow"):
            raise ValueError("Choose refine or grow")
        count(slices, "slices", 1)
        if not np.isfinite(T) or T < 0:
            raise ValueError("Expected nonnegative finite evolution time")
        dt = T/slices
        psi = self.seed.psi.copy()
        for j in range(slices if T else 0):
            u = (j+.5)/slices
            s = np.sin(np.pi*u/2)**2
            if exact:
                H = (self.ref.path_hamiltonian(u) if route == "refine"
                     else (1-s)*self.start + s*self.model.H)
                w, V = np.linalg.eigh(H)
                psi = V @ (np.exp(-1j*dt*w)*(V.T.conj() @ psi))
            elif route == "grow":
                psi = growth_step(self.name, dt, s) @ psi
            else:
                # Only here, on an uncontrolled path, may we omit the scalar phase.
                psi = self.projected(psi, (1-s)*dt/2)
                psi = self.model.step(s*dt) @ psi
                psi = self.projected(psi, (1-s)*dt/2)
        # Merge adjacent exponentials of the same A across slice boundaries.
        cost = self.seed.cnot
        if T:
            cost += slices*self.model.RAMP_CNOT
            if route == "refine":
                cost += (slices+1)*self.A_cost
        return replace(self.seed, route=route, psi=state(psi, len(self.model.H)),
                       cnot=None if exact and T else cost)


def specialized_seed(name):
    """Chapter 7 low-cost controls. Pairing starts with two filled levels."""
    if name == "pairing":
        return Input(name, "simple", pairing.REF, 0)
    if name == "heisenberg":
        return Input(name, "simple", heisenberg.REF, heisenberg.SEED_CNOT)
    model = MODELS[name]
    return Input(name, "simple", model.seed(), model.SEED_CNOT)
