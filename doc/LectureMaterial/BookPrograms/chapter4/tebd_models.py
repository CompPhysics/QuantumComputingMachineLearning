"""Shared Hamiltonian layers for TEBD and gate simulations in Chapter 4.

The physical site order, couplings, and boundary conditions are those of
chapter3/dmrg_models.py. The TEBD gate acts on the two endpoint sites after
relocation. The circuit acts directly in the original qubit ordering. Both
use the same chronological list of physical terms, including scalar shifts.
"""
from numbers import Real
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "chapter3"),
                str(here.parent / "common")]
from circuit import Circuit
from dmrg_models import make_model
from matrixfunctions import expm_hermitian
from pauli import PauliSum
from pauli_circuits import pauli_rotation
from product_formulas import formula_sequence


def _matchings(model):
    """Group edges into disjoint physical bonds, each visited once."""
    L = model.L
    if model.name in ("lipkin", "pairing"):
        # Round robin: hold site 0 fixed and rotate the other L-1 sites.
        # For L=4 the rounds are (01,23), (02,13), (03,12).
        wheel = list(range(1, L))
        for _ in range(L-1):
            pairs = [(0, wheel[0])]
            for k in range(1, L//2):
                a, b = wheel[k], wheel[-k]
                pairs.append((min(a, b), max(a, b)))
            yield sorted(pairs)
            wheel = wheel[1:] + wheel[:1]
    else:
        yield [(i, i+1) for i in range(0, L-1, 2)]
        odd = [(i, i+1) for i in range(1, L-1, 2)]
        if model.periodic:                 # L even, L > 2 in make_model
            odd.insert(0, (0, L-1))
        if odd:
            yield odd


def _onsite(model, i):
    p = model.couplings
    if model.name == "lipkin":
        return PauliSum({"Z": -p["eps"]/2})
    if model.name == "pairing":
        # The diagonal part of the pair interaction contributes -g n_i/2.
        a = p["xi"]*i - p["g"]/4
        return PauliSum({"I": a, "Z": -a})
    if model.name == "hubbard":
        a = p["U"]/4
        return PauliSum({"II": a, "ZI": -a, "IZ": -a, "ZZ": a})
    return PauliSum(n_qubits=1)             # Heisenberg has no site field


def _bond(model):
    """Local Pauli words for two adjacent sites. Each set commutes."""
    p = model.couplings
    if model.name == "lipkin":
        V, W = p["V"], p["W"]
        return PauliSum({"XX": (V+W)/2, "YY": (W-V)/2})
    if model.name == "pairing":
        return PauliSum({"XX": -p["g"]/4, "YY": -p["g"]/4})
    if model.name == "heisenberg":
        return PauliSum({w: p["J"]/4 for w in ("XX", "YY", "ZZ")})
    if model.name == "hubbard":
        # Local wire order (i up, i down, j up, j down). Each hop passes
        # one other orbital even when the sites are adjacent.
        return PauliSum({w: -p["t"]/2 for w in ("XZXI", "YZYI", "IXZX", "IYZY")})
    raise ValueError("Unknown model")


def _local_layers(model):
    """Keep local words here so TEBD never needs register-length strings."""
    sites = [(i, None, _onsite(model, i)) for i in range(model.L)]
    sites = [entry for entry in sites if entry[2].terms]
    groups = [sites] if sites else []
    bond = _bond(model)
    if bond.terms:
        for matching in _matchings(model):
            groups.append([(i, j, bond) for i, j in matching])
    return groups


def _embed(model, i, j, local):
    """Full Pauli sum on the original register, with the JW string restored."""
    m = model.d.bit_length() - 1           # qubits per physical site
    left = "I"*(m*i)
    if j is None:
        right = "I"*(m*(model.L-i-1))
        words = {left+w+right: c for w, c in local.terms.items()}
    else:
        # Hubbard hopping crosses BOTH orbitals on every intermediate site.
        middle = ("Z" if model.name == "hubbard" else "I") * (m*(j-i-1))
        right = "I"*(m*(model.L-j-1))
        words = {left+w[:m]+middle+w[m:]+right: c for w, c in local.terms.items()}
    return PauliSum(words, m*model.L)


def layers(model):
    """List layers of (i, j, h, H) with disjoint sites within each layer.

    j=None denotes an on-site generator. h is the small Hermitian matrix
    for the physical site(s) placed next to each other. H is its PauliSum
    on the complete register, including any intervening parity factors.
    The sum of all H reproduces the Hamiltonian of the selected encoding.
    """
    return [[(i, j, h.matrix(), _embed(model, i, j, h)) for i, j, h in group]
            for group in _local_layers(model)]


def _sequence(model, dt, order):
    if (isinstance(order, bool) or not isinstance(order, (int, np.integer))
            or order not in (1, 2)):
        raise ValueError("Choose integer order 1 (Lie) or 2 (Strang)")
    if isinstance(dt, bool) or not isinstance(dt, Real) or not np.isfinite(dt):
        raise ValueError("dt must be finite and real")
    groups = _local_layers(model)
    if not groups:
        return
    for pos, (k, scale) in enumerate(formula_sequence(len(groups), order)):
        group = groups[k]
        # A single full middle layer. Reverse the other layers AND their
        # internal gate order on the return pass. At finite cap the locations
        # of the truncations matter even for commuting ideal gates.
        if pos >= len(groups):
            group = reversed(group)
        for i, j, h in group:
            yield i, j, h, scale*dt


def schedule(model, dt, order=2):
    """One chronological TEBD step as (i, j, U) gates, U = exp(-i tau h).

    For a remote Hubbard hop move the whole right site next to the left
    by fermionic site exchanges, apply U and undo the exchanges. For the
    other three models use ordinary site exchanges. No dense global matrix
    or state is built.
    """
    return [(i, j, expm_hermitian(h.matrix(), -1j*tau))
            for i, j, h, tau in _sequence(model, dt, order)]


def step_circuit(model, dt, order=2):
    """Return (Circuit, phase) for one step. Multiply the output by phase.

    Each local generator consists of commuting Pauli words. Compiling each
    word separately therefore adds no splitting error. Counts assume
    arbitrary connectivity without optimizations between gates or steps.
    """
    n = model.L * (model.d.bit_length()-1)
    circuit = Circuit(n)
    scalar = 0.
    for i, j, h, tau in _sequence(model, dt, order):
        for word, coefficient in _embed(model, i, j, h).terms.items():
            theta = tau*coefficient
            if word == "I"*n:
                scalar += theta
            else:
                pauli_rotation(circuit, word, theta)
    return circuit, np.exp(-1j*scalar)
