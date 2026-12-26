"""Three eight-qubit families for the FYS5419/9419 semester projects.

A string is written from site zero (most significant) to the last site.
Hubbard uses the Chapter 3 site-major order (up, down) within each site.
The eight qubits are four local MPS sites of dimension four in that case.
"""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter3"))
from dmrg_models import _mpo, exact, make_model, matrix

NAMES = ("pairing", "heisenberg", "hubbard")
BITS = (np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1


def _check(name):
    if name not in NAMES:
        raise ValueError(f"Choose one of {NAMES}")


def grid(name):
    """Increasing g, exchange anisotropy Delta or U/t. Row 24 is a training point."""
    _check(name)
    scale = 4 if name == "hubbard" else 1
    return scale * (8 + 3 * np.arange(81)) / 80


def labels():
    """Same index split as the Chapter 12 Lipkin family, with no shared couplings."""
    i = np.arange(81)
    groups = np.full(len(i), "train", dtype="<U16")
    groups[i % 4 == 2] = "validation"
    groups[i % 4 == 3] = "interpolation"
    groups[(i >= 32) & (i <= 40)] = "gap"
    groups[i > 60] = "extrapolation"
    return groups


def model(name, value):
    """The Chapter 3 MPO with its conserved charges, product seed and boundaries.

    For XXZ we keep J_xy = 1 and vary only the coefficient of S_z S_z.
    A common positive multiplier of all three terms would leave the ground
    states unchanged. Use matrix(m.mpo) for the anisotropic Hamiltonian.
    """
    _check(name)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("The coupling must be finite")
    if name == "pairing":
        return make_model(name, 8, xi=1., g=value)
    if name == "hubbard":
        return make_model(name, 4, periodic=True, t=1., U=value)

    ring = make_model("heisenberg", 8, periodic=True, J=1.)
    plus = np.array([[0., 1.], [0., 0.]])
    sz = np.diag([.5, -.5])
    bonds = [(plus, plus.T / 2), (plus.T, plus / 2), (sz, value * sz)]
    mpo = _mpo([np.zeros((2, 2))] * ring.L, bonds, wrap=np.eye(2))
    return replace(ring, mpo=mpo, couplings={"J": 1., "Delta": value})


def sector(name):
    """Ascending physical indices in the target sector, including every symmetry block."""
    _check(name)
    if name == "hubbard":
        up = BITS[:, ::2].sum(axis=1)
        down = BITS[:, 1::2].sum(axis=1)
        return np.flatnonzero((up == 2) & (down == 2))
    # Four occupied pair levels or four down spins.
    return np.flatnonzero(BITS.sum(axis=1) == 4)


def diagonal(name):
    """A complete Z string supplies one score in [0,1].

    The Hubbard target counts the fraction of up fermions sharing a site
    with a down fermion. At half filling this is twice the usual per-site
    double occupancy. Clipping only acts outside the physical sector and
    defines a bounded measurement also on imperfectly decoded vectors.
    """
    _check(name)
    if name == "pairing":
        return BITS[:, 4:].sum(axis=1) / 4
    if name == "heisenberg":
        return (BITS != np.roll(BITS, -1, axis=1)).mean(axis=1)
    doubles = (BITS[:, ::2] * BITS[:, 1::2]).sum(axis=1)
    return np.minimum(doubles / 2, 1.)


def warmup(name):
    """Verify a small course example in both the physical and sector bases."""
    _check(name)
    size, expected = {
        "pairing": (4, 0.635548473575598),
        "heisenberg": (4, -2.),
        "hubbard": (2, 2. - 2. * np.sqrt(2.)),
    }[name]
    small = make_model(name, size)
    energy, state = exact(small)
    np.testing.assert_allclose(energy, expected, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(matrix(small.mpo) @ state, energy * state, atol=1.e-12)
    return energy
