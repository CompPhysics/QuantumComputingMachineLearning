"""Chapter 6.7.4. Grouped Pauli measurements for the four VQE benchmarks.

One shot returns a bit string shared by every term in one qubit-wise
commuting group. Score the whole group on that string before averaging.
The exact probabilities and variances below are simulator diagnostics.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import gates as G
from pauli import PauliSum


def _positive_count(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0


class Readout:
    """Cache local basis changes and bit-string scores for a small Pauli sum."""

    def __init__(self, H):
        if any(not np.isfinite(c) or abs(np.imag(c)) > 1.e-12 for c in H.terms.values()):
            raise ValueError("Expected a Hermitian Pauli sum with finite coefficients")
        self.n = H.n
        identity = "I" * self.n
        self.constant = float(np.real(H.terms.get(identity, 0.)))
        self.groups = []
        self._settings = []
        # Each row gives the Z outcomes of one qubit, with wire 0 leftmost.
        labels = np.arange(2**self.n)
        z = 1 - 2*((labels >> np.arange(self.n-1, -1, -1)[:, None]) & 1)
        for group in H.commuting_groups(qubitwise=True):
            terms = [word for word in group if word != identity]
            if not terms:
                continue
            self.groups.append(terms)
            basis = [next((p for p in column if p != "I"), "I") for column in zip(*terms)]
            gates = {"X": G.H, "Y": G.H @ G.S.conj().T}
            rotations = [(i, gates[p]) for i, p in enumerate(basis) if p in gates]
            score = np.zeros(len(labels))
            for word in terms:
                support = [i for i, p in enumerate(word) if p != "I"]
                score += H.terms[word].real * np.prod(z[support], axis=0)
            # Combine bit strings with exactly equal energies for faster sampling.
            values, index = np.unique(score, return_inverse=True)
            self._settings.append((rotations, values, index))

    def _distributions(self, psi):
        """Yield the distinct single-shot scores and their probabilities."""
        state = np.asarray(psi, dtype=complex)
        if (state.shape != (2**self.n,) or not np.isfinite(state).all()
                or abs(np.vdot(state, state).real - 1) > 1.e-9):
            raise ValueError("Expected a normalized vector on the Hamiltonian register")
        for rotations, values, index in self._settings:
            v = state
            for q, gate in rotations:
                # Rotate wire q independently for each prefix and suffix.
                v = np.einsum("ab,ibj->iaj", gate, v.reshape(2**q, 2, -1))
            p = np.bincount(index, weights=np.abs(v.ravel())**2, minlength=len(values))
            yield values, p / p.sum()

    def variances(self, psi):
        """One variance per group, including every within-group covariance."""
        return np.array([p @ (x - p @ x)**2 for x, p in self._distributions(psi)])

    def sample(self, psi, shots, rng, repeats=1):
        """Independent energy estimates using shots per setting per repeat."""
        if not _positive_count(shots) or not _positive_count(repeats):
            raise ValueError("shots and repeats must be positive integers")
        energies = np.full(repeats, self.constant)
        for x, p in self._distributions(psi):
            counts = rng.multinomial(shots, p, size=repeats)
            energies += (counts @ x) / shots
        return energies

    def budget(self, psi, sigma=.01):
        """Total preparations for standard error <= sigma, equal shots per group.

        This uses exact group variances at a fixed state. An experiment
        estimating them would have to budget pilot shots separately.
        """
        if (not isinstance(sigma, (int, float, np.integer, np.floating))
                or isinstance(sigma, bool) or not np.isfinite(sigma) or sigma <= 0):
            raise ValueError("sigma must be positive and finite")
        variance = self.variances(psi).sum()
        return len(self.groups) * max(1, int(np.ceil(variance / sigma**2)))


def self_test():
    """Check phases, covariances, constant shifts and shot counts independently."""
    rng = np.random.default_rng(774)
    H = PauliSum({"II": 2., "YI": .3, "IX": -.2, "YX": .7, "ZZ": -.4})
    psi = rng.normal(size=4) + 1j*rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    readout = Readout(H)
    assert len(readout.groups) == 2 and all("II" not in g for g in readout.groups)
    expected = []
    for group in readout.groups:
        A = PauliSum({w: H.terms[w] for w in group}).matrix()
        mean = np.vdot(psi, A @ psi).real
        expected.append(np.linalg.norm(A @ psi - mean*psi)**2)
    np.testing.assert_allclose(readout.variances(psi), expected, atol=1.e-13)
    assert readout.budget(psi, .02) == 2*int(np.ceil(sum(expected)/.02**2))
    samples = readout.sample(psi, 128, rng, repeats=10000)
    assert abs(samples.mean()-H.expectation(psi).real) < 6*np.sqrt(sum(expected)/(128*len(samples)))
    np.testing.assert_allclose(samples.var(), sum(expected)/128, rtol=.06)

    # Each Z fluctuates, yet the sum vanishes on every observed bit string.
    balanced = np.array([0., 1., 1., 0.])/np.sqrt(2)
    cancel = Readout(PauliSum({"ZI": 1., "IZ": 1., "II": .5}))
    np.testing.assert_allclose(cancel.variances(balanced), [0.])
    np.testing.assert_allclose(cancel.sample(balanced, 1, rng, repeats=20), .5)
    assert cancel.budget(balanced) == 1
    assert Readout(PauliSum.identity(2)).budget(psi) == 0


if __name__ == "__main__":
    self_test()
    print("Grouped readout checks passed.")
