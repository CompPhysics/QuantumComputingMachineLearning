"""Section 3.9: four Hamiltonians as finite-state matrix product operators.

Each tensor is W[left, right, output, input]. Site zero is the leftmost
tensor factor. The MPO has open ends even for a Hamiltonian on a ring.
Only the optional checks exact() and matrix() allocate exponential arrays.
"""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from models import HeisenbergModel, HubbardModel, LipkinModel, PairingModel


@dataclass
class Model:
    """Charges label local basis vectors. A zero modulus means integer addition."""
    name: str
    mpo: list
    charges: np.ndarray
    target: np.ndarray
    mod: np.ndarray
    start: list
    periodic: bool
    couplings: dict

    @property
    def L(self):
        return len(self.mpo)

    @property
    def d(self):
        return len(self.charges)


def _mpo(onsite, channels, *, long_range=False, wrap=None):
    """Each (A,B) channel gives A_i B_j for j=i+1, or all i<j.

    If wrap is a matrix F, additional channels give the single closing
    bond A_0 F_1 ... F_{L-2} B_{L-1}. In particular this works for a
    Jordan-Wigner string without assuming a particular particle number.
    """
    L, d, k = len(onsite), len(onsite[0]), len(channels)
    D = 2 + k + (k if wrap is not None else 0)
    eye = np.eye(d)
    result = []
    for i, h in enumerate(onsite):
        W = np.zeros((D, D, d, d))
        W[0, 0] = W[-1, -1] = eye    # waiting to begin, or already finished
        W[0, -1] = h
        for j, (A, B) in enumerate(channels, 1):
            W[0, j], W[j, -1] = A, B
            if long_range:
                W[j, j] = eye          # the second site may be arbitrarily far
            if wrap is not None:
                if i == 0:
                    W[0, j+k] = A
                elif i == L-1:
                    W[j+k, -1] = B
                else:
                    W[j+k, j+k] = wrap
        if i == 0:
            W = W[:1]
        if i == L-1:
            W = W[:, -1:]
        result.append(W)
    return result


def make_model(name, L=4, periodic=True, **couplings):
    """Build a Hamiltonian and specify the sector and one product state.

    Defaults reproduce the four examples in Chapter 7. Override eps,V,W
    (Lipkin), xi,g (pairing), J (Heisenberg) or t,U (Hubbard). The two
    all-to-all models ignore periodic. A two-site ring has just one bond.
    """
    if not isinstance(L, (int, np.integer)) or L < 2 or L % 2:
        raise ValueError("Use an even number of sites L >= 2")
    L = int(L)
    defaults = {
        "lipkin": dict(eps=2., V=-1/3, W=-1/4),
        "pairing": dict(xi=1., g=1.),
        "heisenberg": dict(J=1.),
        "hubbard": dict(t=1., U=4.),
    }
    if name not in defaults:
        raise ValueError(f"Choose one of {list(defaults)}")
    p = defaults[name]
    if couplings.keys() - p.keys():
        raise ValueError(f"Allowed couplings for {name}: {list(p)}")
    p.update({k: float(v) for k, v in couplings.items()})
    if not np.isfinite(list(p.values())).all():
        raise ValueError("Couplings must be finite")
    periodic = bool(periodic and L > 2 and name in ("heisenberg", "hubbard"))
    b = np.array([[0., 1.], [0., 0.]])     # |0><1|
    n = b.T @ b
    Z = np.diag([1., -1.])
    charges = [[0], [1]]
    mod, target = [0], [L//2]
    if name == "lipkin":
        # A bond flips equal bits with V and exchanges unlike bits with W.
        V, W = p["V"], p["W"]
        channels = [(b.T, V*b.T + W*b), (b, V*b + W*b.T)]
        mpo = _mpo([-p["eps"]*Z/2]*L, channels, long_range=True)
        mod, target, start = [2], [0], [0]*L
    elif name == "pairing":
        # Seniority zero. The p=q interaction is part of the onsite energy.
        g = p["g"]
        onsite = [(2*p["xi"]*i - g/2)*n for i in range(L)]
        mpo = _mpo(onsite, [(b.T, -g*b/2), (b, -g*b.T/2)], long_range=True)
        start = [1]*(L//2) + [0]*(L//2)
    elif name == "heisenberg":
        # Here |0> is up and b = S^+. The conserved charge counts down spins.
        J = p["J"]
        channels = [(b, J*b.T/2), (b.T, J*b/2), (Z/2, J*Z/2)]
        mpo = _mpo([np.zeros_like(n)]*L, channels, wrap=np.eye(2) if periodic else None)
        start = [0, 1]*(L//2)
    else:
        # Site digits are 00,01,10,11 in mode order (up,down). Annihilating
        # a down fermion passes the up mode of its own site. F handles
        # whole sites. In the adjoint hopping channel order matters: F c.
        t = p["t"]
        F = np.kron(Z, Z)
        channels = []
        for c in (np.kron(b, np.eye(2)), np.kron(Z, b)):
            channels.extend([(c.T @ F, -t*c), (F @ c, -t*c.T)])
        mpo = _mpo([p["U"]*np.kron(n, n)]*L, channels, wrap=F if periodic else None)
        charges = [[0, 0], [0, 1], [1, 0], [1, 1]]
        mod, target, start = [0, 0], [L//2, L//2], [2, 1]*(L//2)
    return Model(name, mpo, np.array(charges), np.array(target), np.array(mod),
                 start, periodic, p)


def matrix(mpo):
    """Expand a tiny MPO for entrywise checks, including hopping signs."""
    if mpo[0].shape[2]**len(mpo) > 1024:
        raise ValueError("Dense expansion is reserved for small tests")
    blocks = np.ones((1, 1, 1))
    for W in mpo:
        # Append the local output and input as the least significant digits.
        nxt = np.einsum("aij,abst->bisjt", blocks, W)
        size = blocks.shape[1]*W.shape[2]
        blocks = nxt.reshape(W.shape[1], size, size)
    return blocks[0]


def _basis_index(L, occupied):
    return sum(1 << (L-1-i) for i in occupied)


def lipkin_even_basis(L):
    """Columns are normalized J=L/2 states with 0, 2, ... promotions.

    This dense embedding is only for diagnostics on small even systems.
    """
    if not isinstance(L, (int, np.integer)) or not 2 <= L <= 18 or L % 2:
        raise ValueError("Use an even number of pseudospins between 2 and 18")
    promotions = np.array([bin(i).count("1") for i in range(2**int(L))])
    basis = (promotions[:, None] == np.arange(0, L+1, 2)).astype(float)
    return basis / np.linalg.norm(basis, axis=0)


def _lipkin_exact(L, params):
    """Diagonalize all allowed quasispins and embed one even-parity minimizer.

    A singlet pair contributes zero quasispin and one upper-level particle.
    For the book's couplings the minimum has no singlet pairs, J=L/2.
    """
    model = LipkinModel(L, **params)
    best = np.inf
    for pairs in range(L//2 + 1):
        M = L - 2*pairs
        block = model.quasispin_matrix(J=M//2)
        keep = np.arange(pairs % 2, M+1, 2)
        if not len(keep):
            continue
        E, U = np.linalg.eigh(block[np.ix_(keep, keep)])
        if E[0] < best:
            best = E[0]
            # Uniform amplitudes in each Dicke state of the M active spins.
            psi = np.zeros(2**M)
            for k, c in zip(keep, U[:, 0]):
                amplitude = c / np.sqrt(comb(M, k))
                for occupied in combinations(range(M), k):
                    psi[_basis_index(M, occupied)] = amplitude
            for _ in range(pairs):
                psi = np.kron(psi, np.array([0., 1., -1., 0.])/np.sqrt(2))
    return float(best), psi


def exact(model):
    """Independent small-sector reference from common/models.py.

    Return (lowest energy, normalized full vector) in the requested sector.
    At a degeneracy the returned eigenvector is only one possible choice.
    """
    L, p = model.L, model.couplings
    limit = {"lipkin": 18, "pairing": 14, "heisenberg": 14, "hubbard": 6}
    if L > limit[model.name]:
        raise ValueError("Reference diagonalization is for small systems only")
    if model.name == "lipkin":
        return _lipkin_exact(L, p)
    if model.name == "pairing":
        configs, H = PairingModel(L, **p).seniority_zero_matrix(L//2)
        states = [_basis_index(L, c) for c in configs]
    elif model.name == "heisenberg":
        states, H = HeisenbergModel(L, periodic=model.periodic, **p).sector_matrix()
    else:
        # The Slater determinants here already use site-major ordering, so
        # the signs are included in the matrix elements, with no reshuffling.
        hub = HubbardModel(L, periodic=model.periodic, **p)
        basis, H = hub.sector_hamiltonian(L)
        states = [s for s in basis.states
                  if sum(i % 2 == 0 for i in basis.occupied(s)) == L//2]
        keep = [basis.position[s] for s in states]
        H = H[np.ix_(keep, keep)]
    E, U = np.linalg.eigh(H)
    psi = np.zeros(model.d**L)
    psi[states] = U[:, 0]
    return float(E[0]), psi
