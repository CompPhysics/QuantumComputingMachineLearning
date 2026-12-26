"""First report. Exact sector diagonalization and independent two-site DMRG.

Use a real physical vector in the same eight-qubit order at every stage.
D = 0 labels the exact control. A positive D is a total bond cap.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from families import diagonal, grid, labels, matrix, model, sector
from dmrg import solve
from mps_tools import schmidt_weights, sequential, to_vector

ANCHOR = 24
CAPS = (0, 2, 4, 8, 16)
SPLITS = ("train", "validation", "interpolation", "gap", "extrapolation")


@lru_cache(maxsize=250)
def reference(name, index=ANCHOR):
    """Return the physical-sector matrix, ground energy, embedded state and gap."""
    value = grid(name)[index]
    keep = sector(name)
    h = matrix(model(name, value).mpo)
    block = h[np.ix_(keep, keep)]
    np.testing.assert_allclose(block, block.T, atol=1.e-13)
    outside = np.setdiff1d(np.arange(256), keep)
    np.testing.assert_allclose(h[np.ix_(outside, keep)], 0, atol=1.e-13)
    energies, vectors = np.linalg.eigh(block)
    gap = energies[1] - energies[0]
    if gap < 1.e-10:
        raise ValueError("The ground state needs a subspace comparison at a degeneracy")
    psi = np.zeros(256)
    psi[keep] = vectors[:, 0]
    psi.setflags(write=False)
    block.setflags(write=False)
    return block, energies[0], psi, gap


def product(name):
    """The product used to start the Chapter 3 two-site sweeps."""
    m = model(name, grid(name)[ANCHOR])
    index = np.ravel_multi_index(tuple(m.start), (m.d,)*m.L)
    return np.eye(1, 256, index)[0]


def response_check(name, step=1.e-4):
    """Independent energy-derivative check of the observable at the anchor.

    Perturb the upper four pair levels by a common pair energy, or change
    Delta in the XXZ chain, or U in the Hubbard model at t=1.
    """
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Use a positive finite difference step")
    h, _, psi, _ = reference(name)
    idx = sector(name)
    value = grid(name)[ANCHOR]

    def lowest(delta):
        if name == "pairing":
            # Construct the perturbation directly from the low four bits.
            upper = [bin(int(b) & 15).count("1") for b in idx]
            a = h + delta * np.diag(upper)
        else:
            a = matrix(model(name, value + delta).mpo)[np.ix_(idx, idx)]
        return np.linalg.eigvalsh(a)[0]

    slope = (lowest(step)-lowest(-step))/(2*step)
    y = {"pairing": slope/4, "heisenberg": (2-slope)/4, "hubbard": slope/2}
    return float(psi**2 @ diagonal(name)), float(y[name])


@dataclass
class Source:
    name: str
    cap: int
    index: np.ndarray
    values: np.ndarray
    labels: np.ndarray
    states: np.ndarray
    energy: np.ndarray
    exact_energy: np.ndarray
    variance: np.ndarray
    fidelity: np.ndarray
    gap: np.ndarray
    sweeps: np.ndarray
    converged: np.ndarray

    def at(self, index=ANCHOR):
        rows = np.flatnonzero(self.index == index)
        if len(rows) != 1:
            raise ValueError("This grid index is absent from the selected split")
        return int(rows[0])

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as f:
            src = cls(**{k: f[k] for k in f.files})
        src.name, src.cap = str(src.name), int(src.cap)
        src.validate()
        return src

    def validate(self):
        idx = self.index
        if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu"
                or (np.diff(idx) <= 0).any() or idx.min() < 0 or idx.max() >= 81
                or self.states.shape != (len(idx), 256) or np.iscomplexobj(self.states)):
            raise ValueError("Expected ordered grid indices and real eight-qubit vectors")
        np.testing.assert_array_equal(self.values, grid(self.name)[idx])
        np.testing.assert_array_equal(self.labels, labels()[idx])
        keep = sector(self.name)
        np.testing.assert_allclose(np.linalg.norm(self.states, axis=1), 1., rtol=0, atol=1.e-11)
        np.testing.assert_allclose(np.delete(self.states, keep, axis=1), 0., atol=1.e-12)
        for j, row in enumerate(idx):
            h, e0, exact, gap = reference(self.name, int(row))
            x = self.states[j]
            hx = h @ x[keep]
            energy = x[keep] @ hx
            var = np.linalg.norm(hx-energy*x[keep])**2
            overlap = abs(x @ exact)**2
            np.testing.assert_allclose(
                [self.energy[j], self.exact_energy[j], self.variance[j], self.fidelity[j], self.gap[j]],
                [energy, e0, var, overlap, gap], rtol=1.e-10, atol=1.e-11)
            if energy-e0 < gap*(1-overlap) - 1.e-10 or (self.cap == 0 and overlap < 1-1.e-10):
                raise ArithmeticError("Inconsistent spectral weights or exact reference")


def prepare(name, cap, split="train", sweeps=32):
    """Prepare only the requested rows. The solver never sees the reference vector."""
    if split not in SPLITS or isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 0:
        raise ValueError("Check the split and the integer bond cap")
    idx = np.flatnonzero(labels() == split)
    keep = sector(name)
    values = grid(name)[idx]
    rows = []
    for index, value in zip(idx, values):
        h, e0, exact, gap = reference(name, int(index))
        if cap:
            result = solve(model(name, value), cap, sweeps=sweeps)
            x = to_vector(result.cores)
            count, stable = len(result.energies), result.converged
        else:
            x, count, stable = exact, 0, True
        hx = h @ x[keep]
        energy = x[keep] @ hx
        if cap:
            np.testing.assert_allclose(energy, result.energy, rtol=0, atol=1.e-10)
        var = np.linalg.norm(hx-energy*x[keep])**2
        rows.append((x, energy, e0, var, abs(x @ exact)**2, gap, count, stable))
    src = Source(name, cap, idx, values, labels()[idx], *map(np.asarray, zip(*rows)))
    src.validate()
    return src


def cut_losses(name, state, cap):
    """Squared Schmidt tails at whole physical-site cuts in chain order."""
    m = model(name, grid(name)[ANCHOR])
    return np.array([schmidt_weights(state, m.d, cut)[cap:].sum() for cut in range(1, m.L)])


def check_loader(name, cap=4):
    """Compare ideal sequential loading with the same classical MPS."""
    result = solve(model(name, grid(name)[ANCHOR]), cap, sweeps=32)
    x, lost = sequential(result.cores)
    return max(0., 1-abs(np.vdot(to_vector(result.cores), x))**2), float(lost)
