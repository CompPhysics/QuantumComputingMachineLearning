"""Time-evolving block decimation for the Chapter 3 models, using NumPy.

cores[i][a,s,b] has a left bond, a physical site and a right bond.
bonds[i][a] is the charge of the first i sites in block state a.
All sites before center are left canonical, those after it right canonical.
No step or measurement here constructs a vector of length d**L.
"""
from copy import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter3"))
from dmrg import _blocks, _reduce, _split


def _integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool)


def _exchange(model):
    """Swap whole sites. An odd Hubbard site crossing another costs a sign."""
    d = model.d
    parity = (model.charges.sum(axis=1) % 2 if model.name == "hubbard"
              else np.zeros(d, dtype=int))
    swap = np.zeros((d*d, d*d))
    for s in range(d):
        for t in range(d):
            swap[t*d+s, s*d+t] = (-1)**(parity[s]*parity[t])
    return swap


def _groups(labels):
    """Map each distinct charge tuple to its row or column indices."""
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(tuple(label), []).append(i)
    return groups


def _charge_qr(M, rows, cols):
    """Thin QR within each charge sector, without a bond cap.

    The new bond carries one charge label per column of Q. A full QR
    across sectors could mix charges in a rank-deficient subspace.
    """
    allowed = _groups(rows)
    Q = np.zeros_like(M)
    R = np.zeros((M.shape[1], M.shape[1]), dtype=M.dtype)
    charges = []
    for charge, c in _groups(cols).items():
        r = allowed.get(charge, [])
        q, t = np.linalg.qr(M[np.ix_(r, c)], mode="reduced")
        k = len(charges)
        Q[r, k:k+q.shape[1]] = q
        R[k:k+q.shape[1], c] = t
        charges.extend([charge]*q.shape[1])
    rank = len(charges)
    return Q[:, :rank], R[:rank], np.asarray(charges)


class TEBD:
    """Real-time evolution from a product state or a Chapter 3 DMRG result.

    chi is a cap on the TOTAL number of retained Schmidt states per bond.
    None removes this cap. Chapter 3's block SVD drops numerical zeros
    (singular values <= 1e-14) and normalizes after every split.
    losses records the local discarded probability before renormalization
    at each affected cut in physical order. peak includes temporary bonds
    during the exact routing of distant gates.
    """

    def __init__(self, model, chi, start=None):
        if chi is not None and (not _integer(chi) or chi < 1):
            raise ValueError("chi must be a positive integer or None")
        self.model, self.chi = model, None if chi is None else int(chi)
        self.L, self.d = model.L, model.d
        x = np.asarray(model.start if start is None else start)
        if (x.shape != (self.L,) or x.dtype.kind not in "iu"
                or np.any(x < 0) or np.any(x >= self.d)):
            raise ValueError("Need one valid physical index per site")
        basis = np.eye(self.d, dtype=complex)
        self.cores = [basis[s].reshape(1, self.d, 1).copy() for s in x]
        self.bonds = [np.zeros_like(model.target)[None, :]]
        for s in x:
            self.bonds.append(_reduce(self.bonds[-1] + model.charges[s], model.mod))
        if not np.array_equal(self.bonds[-1][0], model.target):
            raise ValueError("Start outside the selected sector")
        self.center, self.peak = 0, 1
        self.losses = []
        self.swap = _exchange(model)
        q = model.charges
        pair = _reduce(q[:, None, :] + q[None, :, :], model.mod).reshape(self.d**2, -1)
        self._forbidden = {len(a): np.any(a[:, None] != a[None, :], axis=2)
                           for a in (q, pair)}

    @classmethod
    def from_dmrg(cls, model, chi, result):
        """Start a quench from a copy of the MPS returned by dmrg.solve.

        A change in coupling is allowed. Keep the same physical basis and
        sector. No initial compression is performed. The last return sweep
        of solve leaves the normalized center at site zero.
        """
        state = cls(model, chi)
        if (len(getattr(result, "cores", ())) != model.L
                or len(getattr(result, "bonds", ())) != model.L + 1):
            raise ValueError("Expected a DMRG result of the same length")
        state.cores = [np.array(A, dtype=complex, copy=True) for A in result.cores]
        state.bonds = [np.array(q, copy=True) for q in result.bonds]
        for q in state.bonds:
            if (q.ndim != 2 or q.shape[1] != len(model.target)
                    or not len(q) or q.dtype.kind not in "iu"):
                raise ValueError("Invalid bond charge labels")
        if (not np.array_equal(state.bonds[0], np.zeros_like(model.target)[None])
                or not np.array_equal(state.bonds[-1], model.target[None])):
            raise ValueError("DMRG boundary charges disagree with the sector")
        state.peak = max(map(len, state.bonds))
        if state.chi is not None and state.chi < state.peak:
            raise ValueError("chi cannot be smaller than the initial MPS bonds")
        for k, A in enumerate(state.cores):
            left, right = state.bonds[k:k+2]
            if A.shape != (len(left), model.d, len(right)) or not np.isfinite(A).all():
                raise ValueError("Invalid DMRG tensor")
            q = _reduce(left[:, None] + model.charges[None, :], model.mod)
            forbidden = np.any(q[:, :, None, :] != right[None, None, :, :], axis=-1)
            if np.any(abs(A[forbidden]) > 1.e-12):
                raise ValueError("DMRG state breaks the selected charges")
            M = A.reshape(len(left), -1)
            # At k=0 the left bond is scalar, so this also checks the norm.
            if not np.allclose(M @ M.conj().T, np.eye(len(left)), atol=1.e-10, rtol=0):
                raise ValueError("Need a normalized right-canonical DMRG state")
        return state

    def _move(self, site):
        """Shift the center via QR, absorbing R into the neighboring tensor."""
        q, mod = self.model.charges, self.model.mod
        while self.center != site:
            k = self.center
            A = self.cores[k]
            m, d, n = A.shape
            if k < site:
                rows = _reduce(self.bonds[k][:, None] + q[None, :], mod)
                Q, R, labels = _charge_qr(A.reshape(m*d, n), rows.reshape(m*d, -1),
                                          self.bonds[k+1])
                self.cores[k] = Q.reshape(m, d, -1)
                self.cores[k+1] = np.tensordot(R, self.cores[k+1], axes=1)
                self.bonds[k+1] = labels
                self.center += 1
            else:
                rows = _reduce(self.bonds[k+1][None, :] - q[:, None], mod)
                Q, R, labels = _charge_qr(A.reshape(m, d*n).T, rows.reshape(d*n, -1),
                                          self.bonds[k])
                self.cores[k] = Q.T.reshape(-1, d, n)
                self.cores[k-1] = self.cores[k-1] @ R.T
                self.bonds[k] = labels
                self.center -= 1

    def _pair(self, i, U, forward, compress):
        """Center the window, act on its physical indices, then split by charge."""
        if self.center < i:
            self._move(i)
        elif self.center > i+1:
            self._move(i+1)
        A, B = self.cores[i:i+2]
        d = self.d
        theta = np.tensordot(A, B, axes=1)
        if U is not None:
            theta = np.einsum("stuv,auvb->astb", U.reshape(d, d, d, d), theta)
        M = theta.reshape(A.shape[0]*d, d*B.shape[2])
        blocks = _blocks(self.bonds[i], self.bonds[i+2], self.model)
        cap = self.chi if compress and self.chi is not None else min(M.shape)
        A, B, labels, loss = _split(M, blocks, cap, d, forward)
        self.cores[i:i+2] = [A, B]
        self.bonds[i+1] = labels
        self.center = i+1 if forward else i
        self.peak = max(self.peak, len(labels))
        if compress:
            self.losses.append(loss)

    def apply(self, i, j, U):
        """Apply a sector-preserving unitary on i, or on i < j in that order.

        For one site pass j=None. For a distant pair supply the same local
        matrix as if the sites were adjacent. Hubbard parity signs follow
        from the exchanges and should not be put into the gate a second time.
        """
        if not _integer(i) or not 0 <= i < self.L:
            raise ValueError("Invalid first site")
        if j is not None and (not _integer(j) or not i < j < self.L):
            raise ValueError("Need i < j < L for a pair")
        i, j = int(i), None if j is None else int(j)
        n = self.d if j is None else self.d**2
        U = np.asarray(U, dtype=complex)
        if (U.shape != (n, n) or not np.isfinite(U).all()
                or np.max(abs(U.conj().T @ U - np.eye(n))) > 1.e-11):
            raise ValueError("Expected a unitary of the local dimension")
        forbidden = self._forbidden[n]
        if np.any(abs(U[forbidden]) > 1.e-12):
            raise ValueError("Gate breaks the conserved charges")
        U = np.where(forbidden, 0., U)
        if j is None:
            # A one-site unitary preserves both canonical conditions.
            self.cores[i] = np.einsum("st,atb->asb", U, self.cores[i])
        elif j == i+1:
            self._pair(i, U, forward=self.center <= i, compress=True)
        else:
            # Bring j next to i, act, and undo all exchanges without a cap.
            for k in range(j-1, i, -1):
                self._pair(k, self.swap, forward=False, compress=False)
            self._pair(i, U, forward=True, compress=False)
            for k in range(i+1, j):
                self._pair(k, self.swap, forward=True, compress=False)
            # Only the physical cuts i+1,...,j can require more states.
            for k in range(i, j):
                if self.chi is None or len(self.bonds[k+1]) <= self.chi:
                    self.losses.append(0.)
                else:
                    self._pair(k, None, forward=True, compress=True)
        return self

    def _at(self, site):
        """Get a center tensor without changing the gauge used for evolution."""
        view = copy(self)
        view.cores, view.bonds = self.cores.copy(), self.bonds.copy()
        view._move(site)  # replaces tensors, never modifies their entries
        return view.cores[site]

    def local(self, i, O):
        """Expectation of a d-by-d operator at site i."""
        O = np.asarray(O, dtype=complex)
        if (not _integer(i) or not 0 <= i < self.L or O.shape != (self.d, self.d)
                or not np.isfinite(O).all()):
            raise ValueError("Invalid site or local operator")
        A = self._at(int(i))
        return np.vdot(A, np.einsum("st,atb->asb", O, A)) / np.vdot(A, A)

    def weights(self, cut):
        """Nonzero Schmidt probabilities after the first cut sites."""
        if not _integer(cut) or not 0 < cut < self.L:
            raise ValueError("Cut must lie between two sites")
        A = self._at(int(cut)-1)
        s = np.linalg.svd(A.reshape(-1, A.shape[-1]), compute_uv=False)
        p = s[s > 1.e-14]**2
        return p / p.sum()

    def entropy(self, cut):
        """Entanglement entropy in bits across an internal bond."""
        p = self.weights(cut)
        return float(-p @ np.log2(p))
