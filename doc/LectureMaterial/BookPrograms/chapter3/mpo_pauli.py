"""Chapter 3. Read the Chapter 3 MPOs as Pauli sums and check the mapping.

Site zero and qubit zero are both leftmost. Each Hubbard site contributes
two consecutive letters (up, down). The spin-major comparison rebuilds the
fermionic Hamiltonian in the other order before applying Jordan–Wigner.
"""
from itertools import product
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "common")]
from dmrg_models import exact, make_model
from jordanwigner import JordanWigner
from mapped_models import compact_pairing, lipkin_level_encoding
from models import HeisenbergModel, HubbardModel, LipkinModel, PairingModel
from pauli import PauliSum, string_matrix


def _local_basis(n):
    """Return the one- or two-qubit Pauli basis in tensor-factor order."""
    words = ["".join(p) for p in product("IXYZ", repeat=n)]
    return words, np.array([string_matrix(p) for p in words])


def mpo_to_pauli(mpo, tol=1e-12):
    """Expand an open-ended MPO by tracing only its local 2x2 or 4x4 blocks.

    W[left, right, output, input] is the convention in dmrg_models.py.
    Paths ending on the same bond label with the same Pauli prefix add
    coherently. Apply the absolute threshold only to final coefficients.
    A small MPO can still produce exponentially many distinct strings.
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Need a finite nonnegative tolerance")
    partial = [{"": 1.0}]  # one initial bond label, one empty word
    n = 0
    bases = {}
    for tensor in mpo:
        W = np.asarray(tensor)
        if (W.ndim != 4 or W.shape[0] != len(partial) or W.shape[1] < 1
                or W.shape[2] != W.shape[3] or W.shape[2] not in (2, 4)
                or not np.all(np.isfinite(W))):
            raise ValueError("Check MPO bonds, local dimensions and finite entries")
        d = W.shape[2]
        if d not in bases:
            bases[d] = _local_basis(d.bit_length() - 1)
        words, P = bases[d]
        n += len(words[0])
        # Tr(P† W_ab) / d. Complex conjugation matters for an odd number of Ys.
        C = np.einsum("pst,abst->abp", P.conj(), W) / d
        following = [{} for _ in range(W.shape[1])]
        for a, b, k in zip(*np.nonzero(C)):
            out = following[b]
            for prefix, amplitude in partial[a].items():
                if amplitude != 0:
                    word = prefix + words[k]
                    out[word] = out.get(word, 0) + amplitude * C[a, b, k]
        partial = following
    if n == 0 or len(partial) != 1:
        raise ValueError("Need a nonempty MPO with one final bond label")
    return PauliSum(partial[0], n).simplify(tol)


def mapped_pauli(model, order="site"):
    """Independently build the Chapter 3 Pauli representation of a model.

    Use a doublet qubit for Lipkin, a seniority-zero qubit for pairing,
    a physical spin for Heisenberg and both fermionic modes for Hubbard.
    """
    L, p = model.L, model.couplings
    if order != "site" and not (order == "spin" and model.name == "hubbard"):
        raise ValueError("Use 'site' for all models or 'spin' for Hubbard")
    if model.name == "lipkin":
        return lipkin_level_encoding(LipkinModel(L, **p))
    if model.name == "pairing":
        return compact_pairing(PairingModel(L, **p))
    if model.name == "heisenberg":
        spin = HeisenbergModel(L, periodic=model.periodic, **p)
        terms = {}
        for i, j in spin.bonds:
            for letter in "XYZ":
                word = ["I"] * L
                word[i] = word[j] = letter
                terms["".join(word)] = spin.J / 4
        return PauliSum(terms, L)
    if model.name == "hubbard":
        hub = HubbardModel(L, periodic=model.periodic, **p)
        perm = list(range(2 * L))
        if order == "spin":
            perm = perm[::2] + perm[1::2]  # new position k holds old mode perm[k]
        h = hub.h[np.ix_(perm, perm)]
        v = hub.v[np.ix_(perm, perm, perm, perm)]
        return JordanWigner(2 * L).map_hamiltonian(h, v)
    raise ValueError("Unknown model")


def projected_jw(model):
    """Check the compact encoding by projecting the full JW Pauli sum.

    Logical 0,1 are the two-mode states 10,01 (Lipkin) or 00,11 (pairing).
    Each two-letter Pauli product either leaves this subspace entirely
    or reduces to a signed single Pauli. Project the completed Hamiltonian
    term by term. Projecting each ladder operator before multiplication
    would lose transitions through intermediate occupations.
    """
    if model.name == "lipkin":
        fermions = LipkinModel(model.L, **model.couplings)
        keep = [2, 1]
    elif model.name == "pairing":
        fermions = PairingModel(model.L, **model.couplings)
        keep = [0, 3]
    else:
        raise ValueError("The two-mode projection applies to Lipkin or pairing")
    full = JordanWigner(2 * model.L).map_hamiltonian(fermions.h, fermions.v)
    reduced = {}
    words, basis = _local_basis(2)
    for word, P in zip(words, basis):
        block = PauliSum.from_matrix(P[np.ix_(keep, keep)])
        if block.terms:
            reduced[word], = block.terms.items()
    terms = {}
    for word, coeff in full.terms.items():
        logical = ""
        for j in range(0, len(word), 2):
            pair = word[j:j+2]
            if pair not in reduced:
                break
            letter, sign = reduced[pair]
            logical += letter
            coeff *= sign
        else:
            terms[logical] = terms.get(logical, 0) + coeff
    return PauliSum(terms, model.L).simplify()


def operator_ranks(H, tol=1e-12):
    """Operator Schmidt ranks at qubit cuts 1,...,n-1 for a PauliSum.

    Each row is a left Pauli word, each column a right word. Omit all
    identically zero rows and columns. Normalizing the Pauli bases changes
    all singular values by the same factor, so use a relative threshold.
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Need a finite nonnegative tolerance")
    if not H.terms:
        return (0,) * max(0, H.n - 1)
    ranks = []
    for cut in range(1, H.n):
        left = {p: i for i, p in enumerate(sorted({w[:cut] for w in H.terms}))}
        right = {p: i for i, p in enumerate(sorted({w[cut:] for w in H.terms}))}
        C = np.zeros((len(left), len(right)), dtype=complex)
        for word, coeff in H.terms.items():
            C[left[word[:cut]], right[word[cut:]]] = coeff
        s = np.linalg.svd(C, compute_uv=False)
        ranks.append(int(np.count_nonzero(s > tol * s[0])))
    return tuple(ranks)


def max_difference(H, G):
    """Largest absolute coefficient error, including the identity word."""
    if H.n != G.n:
        raise ValueError("Compare operators on the same register")
    return max((abs(H.terms.get(p, 0) - G.terms.get(p, 0))
                for p in H.terms.keys() | G.terms.keys()), default=0.)


if __name__ == "__main__":
    print("model        strings   max weight   operator ranks       max coefficient error")
    for name in ("lipkin", "pairing", "heisenberg", "hubbard"):
        model = make_model(name)
        H = mpo_to_pauli(model.mpo)
        err = max_difference(H, mapped_pauli(model))
        if name in ("lipkin", "pairing"):
            err = max(err, max_difference(H, projected_jw(model)))
        print(f"{name:12} {H.n_strings():5d} {H.max_weight():12d}   "
              f"{str(operator_ranks(H)):22s} {err:.2g}")
        assert err < 1e-12
    spin = mapped_pauli(make_model("hubbard"), order="spin")
    print("Hubbard in spin order:", spin.n_strings(), "strings, operator ranks", operator_ranks(spin))
