"""Chapter 3. Scan all orbital orders of the four-site Hubbard ring.

Each tuple lists original site-major orbitals in new wire order. We choose
the encoding before preparation. The CNOT estimates concern one first-order
step with separate Pauli rotations and no cancellations between gadgets.
"""
from itertools import permutations
from math import factorial
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here)]
from mpo_pauli import make_model, mpo_to_pauli, operator_ranks
from dmrg_models import exact
from mps_tools import schmidt_weights
from orbital_order import reorder_pauli, reorder_state, step_cost


def _cut_table(H, psi):
    """Cache one representative of each nonempty proper subset of modes.

    Rearrangements within either side act as local fermionic unitaries
    across that cut. Both the state spectrum and the operator Schmidt
    rank are invariant under them. Moving orbitals across the cut still
    requires the fermionic signs in reorder_state and reorder_pauli.
    """
    table = {}
    for mask in range(1, (1 << H.n) - 1):
        left = tuple(j for j in range(H.n) if mask & (1 << j))
        right = tuple(j for j in range(H.n) if not mask & (1 << j))
        order = left + right
        weights = schmidt_weights(reorder_state(psi, order), 2, len(left))
        rank = operator_ranks(reorder_pauli(H, order))[len(left) - 1]
        table[mask] = (int(np.count_nonzero(weights > 1e-13)), rank,
                       float(weights[4:].sum()))
    return table


def _costs(order):
    """Count the two hopping strings per edge and the four on-site ZZs."""
    pos = [0] * len(order)
    for j, orbital in enumerate(order):
        pos[orbital] = j
    # Old orbital p hops to (p+2) mod 8 on the next site with the same spin.
    # A hop spans d wire intervals. Each of its two strings costs 2d CNOTs.
    hops = sum(abs(pos[p] - pos[(p + 2) % 8]) for p in range(8))
    logical = 4 * hops + 2 * 4
    # Hopping supports are contiguous. For each intervening wire in a ZZ
    # use two SWAPs (6 CNOTs) or a restored parity ladder (4 extra CNOTs).
    gaps = sum(abs(pos[p] - pos[p + 1]) - 1 for p in range(0, 8, 2))
    return logical, logical + 6 * gaps, logical + 4 * gaps


def scan():
    """One row per order. Ranks and chi=4 tail are maxima over seven cuts."""
    model = make_model("hubbard")
    _, ground = exact(model)
    cuts = _cut_table(mpo_to_pauli(model.mpo), ground)
    rows = []
    for order in permutations(range(8)):
        mask = state_rank = operator_rank = 0
        tail4 = 0.
        for orbital in order[:-1]:
            mask |= 1 << orbital
            s, r, tail = cuts[mask]
            state_rank = max(state_rank, s)
            operator_rank = max(operator_rank, r)
            tail4 = max(tail4, tail)
        logical, swap, parity = _costs(order)
        rows.append(dict(order=order, state_rank=state_rank, operator_rank=operator_rank,
                         tail4=tail4, logical=logical, swap=swap, parity=parity))
    return rows


OBJECTIVES = ("state_rank", "operator_rank", "tail4", "logical", "swap", "parity")


def minimizing_orders(rows, objective):
    """Return all optimal orbital orders, allowing roundoff in Schmidt tails."""
    if objective not in OBJECTIVES:
        raise ValueError(f"choose one of {OBJECTIVES}")
    if not rows:
        raise ValueError("no candidate orders")
    best = min(row[objective] for row in rows)
    return {row["order"] for row in rows if abs(row[objective] - best) < 1e-12}


if __name__ == "__main__":
    rows = scan()
    assert len(rows) == factorial(8)
    print(f"Four-site Hubbard ring, U/t = 4, {len(rows)} orders")
    print("quantity        minimum     orders at minimum")
    for field in OBJECTIVES:
        best = min(row[field] for row in rows)
        count = len(minimizing_orders(rows, field))
        print(f"{field:14} {best:10.7g} {count:11d}")
    for field, expected in (("operator_rank", 7), ("logical", 56),
                            ("swap", 104), ("parity", 104)):
        assert min(row[field] for row in rows) == expected
    example = next(row for row in rows if row["order"] == (0, 4, 2, 6, 1, 5, 3, 7))
    assert example["operator_rank"] == 7 and example["logical"] == 72
    print("Example:", example)

    # Check the subset shortcut against full, unsorted permutations.
    model = make_model("hubbard")
    _, psi = exact(model)
    H = mpo_to_pauli(model.mpo)
    for row in [example] + rows[::3001]:
        G = reorder_pauli(H, row["order"])
        x = reorder_state(psi, row["order"])
        spectra = [schmidt_weights(x, 2, i) for i in range(1, 8)]
        assert row["logical"] == step_cost(G)[1]
        assert row["operator_rank"] == max(operator_ranks(G))
        assert row["state_rank"] == max(np.count_nonzero(p > 1e-13) for p in spectra)
        assert abs(row["tail4"] - max(p[4:].sum() for p in spectra)) < 1e-12
