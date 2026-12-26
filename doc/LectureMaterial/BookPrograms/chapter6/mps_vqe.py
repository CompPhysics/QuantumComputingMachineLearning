"""Section 6.7.4. Compare product and MPS references under identical rotations.

The small-sector simulator batches the four shifts for each parameter.
All preparation and rotation gates are also compiled on the full register.
Only the diagnostics use the known ground energy and eigenvectors.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here)] + [str(here.parent / d) for d in ("chapter3", "chapter5", "common")]
from circuit import Circuit
from dmrg import solve
from dmrg_models import make_model
from mps_tools import schmidt_weights, to_vector
from mps_qpe import trial, spectrum
from optimize import minimize
from orbital_order import reorder_state, spin_order
from pauli import PauliSum
from pauli_circuits import pauli_rotation
from qft import positive_int
from vqe_models import pair_generator, single_generator

CAPS = {"lipkin": 2, "pairing": 2, "heisenberg": 2, "hubbard": 8}
RING = ((0, 1), (2, 3), (0, 3), (1, 2))
TARGET = 1.e-3


@lru_cache(None)
def generators(name, extended=False):
    """One layer, in chronological order. Each generator has gaps 1 and 2."""
    if extended:
        if name != "lipkin":
            raise ValueError("Conditional extension is for Lipkin only")
        base = generators(name)
        return base + (base[0]*PauliSum.single(4, 2, "Z"),)
    if name == "lipkin":
        # Rotate |00> and |11>, leaving the other two occupations alone.
        return tuple(.5 * (PauliSum.single(4, i, "X") * PauliSum.single(4, j, "Y")
                         + PauliSum.single(4, i, "Y") * PauliSum.single(4, j, "X"))
                     for i, j in combinations(range(4), 2))
    if name == "pairing":
        edges = ((0, 2), (0, 3), (1, 2), (1, 3), (0, 1), (2, 3))
    elif name == "heisenberg":
        edges = RING + ((0, 2), (1, 3))
    elif name == "hubbard":
        # Interleave spins only through a sign selected by the opposite occupation.
        free, correlated = [], []
        for spin in (0, 4):
            for i, j in RING:
                g = single_generator(8, i+spin, j+spin)
                free.append(g)
                correlated.append(PauliSum.single(8, i+4-spin, "Z") * g)
        return tuple(free + correlated)
    else:
        raise ValueError("Unknown model")
    return tuple(pair_generator(4, i, j) for i, j in edges)


@lru_cache(None)
def _indices(name):
    """Allowed computational strings in the Chapter 5 wire order."""
    if name not in CAPS:
        raise ValueError("Unknown model")
    n = 8 if name == "hubbard" else 4
    bits = np.indices((2,)*n).reshape(n, -1)
    if name == "lipkin":
        keep = bits.sum(axis=0) % 2 == 0
    elif name == "hubbard":
        keep = (bits[:4].sum(axis=0) == 2) & (bits[4:].sum(axis=0) == 2)
    else:
        keep = bits.sum(axis=0) == 2
    return np.flatnonzero(keep)


@lru_cache(None)
def _rotations(name, extended=False):
    """Disjoint pairs of amplitudes coupled by each real skew generator -iG."""
    idx = _indices(name)
    pairs = []
    for g in generators(name, extended):
        full = -1j*g.matrix()
        A = full[np.ix_(idx, idx)]
        i, j = np.nonzero(np.tril(A, -1))
        if (not np.allclose(A.imag, 0) or not np.allclose(A, -A.T)
                or not np.allclose(abs(A[i, j]), 1)
                or len(set(i) | set(j)) != 2*len(i)
                or not np.allclose(np.linalg.norm(full[:, idx]), np.linalg.norm(A))):
            raise ArithmeticError("Expected disjoint real rotations inside the sector")
        pairs.append((i, j, A[i, j].real))
    return tuple(pairs)


class Correction:
    """A fixed prepared state followed by independent real rotations."""

    def __init__(self, tr, layers=1, extended=False, reverse=False):
        self.tr = tr
        self.layers = positive_int(layers, "layers")
        self.idx = _indices(tr.name)
        self.generators = generators(tr.name, extended) * self.layers
        self.rotations = _rotations(tr.name, extended) * self.layers
        if reverse:
            # The full circuit and the sector simulation must use the same order.
            self.generators = self.generators[::-1]
            self.rotations = self.rotations[::-1]
        self.n_params = len(self.generators)
        self.H = tr.H.matrix()[np.ix_(self.idx, self.idx)]
        if not np.isclose(np.linalg.norm(tr.psi[self.idx]), 1, atol=1e-11, rtol=0):
            raise ValueError("Input outside the target sector")

    def _angles(self, theta):
        x = np.asarray(theta)
        if x.shape != (self.n_params,) or not np.isrealobj(x) or not np.isfinite(x).all():
            raise ValueError("Expected one finite real angle for each rotation")
        return x.astype(float)

    def _batch(self, angles):
        """One column per point in parameter space, one row per allowed ket."""
        v = np.repeat(self.tr.psi[self.idx, None], len(angles), axis=1)
        for (i, j, sign), theta in zip(self.rotations, angles.T):
            c = np.cos(theta)
            s = sign[:, None]*np.sin(theta)
            x, y = v[i], v[j]
            v[i], v[j] = c*x+s*y, c*y-s*x
        return v

    def state(self, theta):
        state = np.zeros_like(self.tr.psi)
        state[self.idx] = self._batch(self._angles(theta)[None, :])[:, 0]
        return state

    def _energies(self, batch):
        v = self._batch(batch)
        return np.sum(v.conj()*(self.H @ v), axis=0).real

    def energy(self, theta):
        return float(self._energies(self._angles(theta)[None, :])[0])

    def gradient(self, theta):
        """The four-term rule, generalized parameter shift, for each independent angle."""
        theta = self._angles(theta)
        x = (2*np.arange(4)+1)*np.pi/4
        weights = (-1.)**np.arange(4)/(8*np.sin(x/2)**2)
        points = np.repeat(theta[None, :], 4*self.n_params, axis=0)
        points[np.arange(len(points)), np.arange(len(points))//4] += np.tile(x, self.n_params)
        return self._energies(points).reshape(-1, 4) @ weights

    def circuit(self, theta):
        """Full preparation plus correction. No gate fusion, even for a zero angle."""
        circ = Circuit(self.tr.circuit.n).append(self.tr.circuit)
        for g, angle in zip(self.generators, self._angles(theta)):
            for word, c in g.terms.items():
                pauli_rotation(circ, word + "I"*self.tr.work, float(c.real)*angle)
        return circ


@dataclass
class Fit:
    theta: np.ndarray
    psi: np.ndarray
    history: list
    iterations: int
    evaluations: int
    gradient_calls: int
    stop: str


def fit(ans, theta0=None, maxiter=60, gtol=1.e-7):
    """Use the book BFGS routine. Count trials, rejected steps and all shifts.

    Record the initial point and each accepted update. The optimizer does not
    see E0. 'energies' charges the gradient at the recorded point. 'at_value'
    counts evaluations up to the energy itself, before that gradient.
    """
    maxiter = positive_int(maxiter, "maxiter")
    if not np.isfinite(gtol) or gtol <= 0:
        raise ValueError("gtol must be finite and positive")
    x0 = np.zeros(ans.n_params) if theta0 is None else ans._angles(theta0)
    steps, calls = [], 0
    last = None

    def fun(x):
        nonlocal calls, last
        last = ans.energy(x)
        calls += 1
        return last

    def grad(x):
        nonlocal calls
        g = ans.gradient(x)
        before = calls
        calls += 4*ans.n_params
        steps.append(dict(iteration=len(steps), energy=last, at_value=before,
                          energies=calls, grad_norm=float(np.linalg.norm(g))))
        return g

    x, _, _ = minimize(fun, x0, grad, tol=1.e-12, maxiter=maxiter, gtol=gtol)
    stop = ("gradient" if steps[-1]["grad_norm"] < gtol else
            "limit" if len(steps)-1 == maxiter else "small_step")
    return Fit(x, ans.state(x), steps, len(steps)-1, calls, len(steps), stop)


def diagnostics(name, psi):
    """Post-run sector energy, overlap and entropy across two whole sites."""
    E, V = spectrum(name)
    psi = np.asarray(psi)
    if (psi.shape != (len(V),) or not np.isfinite(psi).all()
            or not np.isclose(np.linalg.norm(psi), 1., rtol=0, atol=1e-10)):
        raise ValueError("Need a normalized physical state")
    outside = np.ones(len(psi), dtype=bool)
    outside[_indices(name)] = False
    leakage = float(np.linalg.norm(psi[outside])**2)
    if leakage > 1.e-18:
        raise ValueError("State outside the intended symmetry sector")
    weights = abs(V.conj().T @ psi)**2
    weights /= weights.sum()
    energy = float(E @ weights)
    w0 = float(weights[abs(E-E[0]) < 1.e-10].sum())
    if name == "hubbard":
        psi = reorder_state(psi, np.argsort(spin_order(4)))
    values = schmidt_weights(psi, 4 if name == "hubbard" else 2, 2)
    live = values[values > 0]
    return dict(energy=energy, error=energy-float(E[0]), overlap=w0,
                entropy=float(-live @ np.log2(live)), rank=int(sum(values > 1.e-12)),
                leakage=leakage)


def classical(name, chi):
    """Independent classical baseline. No preparation, circuit or sampling."""
    model = make_model(name)
    solution = solve(model, chi)
    psi = to_vector(solution.cores)
    if name == "hubbard":
        psi = reorder_state(psi, spin_order(4))
    stats = diagnostics(name, psi)
    assert abs(solution.energy-stats["energy"]) < 1.e-10
    return dict(model=name, chi=chi, sweeps=len(solution.energies), converged=solution.converged,
                entries=sum(A.size for A in solution.cores), **stats)


def lipkin_bound(tr):
    """Lower bound on the energy error for any depth of the six generators.

    A commutes with the corrections. For any real t, <H> >= E_min(H+tA)-t<A>.
    At a smooth maximum the tilted eigenstate has the reference value of <A>.
    This small-system diagnostic is separate from optimization.
    """
    if tr.name != "lipkin":
        raise ValueError("The invariant is specific to the Lipkin circuit")
    R = np.array([[0, 1-1j], [1+1j, 0]])/np.sqrt(2)
    A = np.kron(np.kron(R, R), np.kron(R, R))
    idx = _indices(tr.name)
    a = float(np.vdot(tr.psi, A @ tr.psi).real)
    H = tr.H.matrix()[np.ix_(idx, idx)]
    A = A[np.ix_(idx, idx)]
    low, high = -1., 1.
    for _ in range(50):
        t = (low+high)/2
        E, V = np.linalg.eigh(H+t*A)
        if np.vdot(V[:, 0], A @ V[:, 0]).real > a:
            low = t
        else:
            high = t
    return dict(invariant=a, multiplier=t, error=float(E[0]-t*a-tr.E0))
