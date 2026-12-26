"""Part I. Prepare and audit Lipkin states. Bit 0 is the leftmost factor.

D=0 names the exact control. D>0 is a two-site DMRG bond cap. The dense
vectors here are for eight-spin checks and for the later learning problem.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

PROGRAMS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROGRAMS / d) for d in ("chapter3", "chapter12", "common")]
from dmrg import solve
from dmrg_models import make_model, matrix, exact
from mps_tools import schmidt_weights, sequential, to_vector
from lipkin_family import LipkinFamily

N = 8
ANCHOR = 1.44                        # training index 48, not in the excluded gap
SPLITS = ("train", "validation", "interpolation", "gap", "extrapolation")
POPCOUNT = np.array([bin(i).count("1") for i in range(2**N)])
UP = POPCOUNT / N
BASIS = LipkinFamily().physical()    # columns |n> for n=0,2,...,8
WIRES = np.arange(2**N)
PAIRS = np.array([(1 << a) + (1 << b) for a in range(N) for b in range(a)])


def model(chi):
    return make_model("lipkin", N, eps=1., W=0., V=-chi/(N-1))


def check_conventions(chi=ANCHOR):
    """Reproduce the week-6 references before switching to the N=8 family."""
    old = [exact(make_model("lipkin", n))[0] for n in (2, 4)]
    np.testing.assert_allclose(old, [-2.0275875101, -4.2128766973], atol=1e-9, rtol=0)
    h = matrix(model(chi).mpo)
    block = LipkinFamily().hamiltonian(chi)
    np.testing.assert_allclose(BASIS.T @ BASIS, np.eye(5), atol=1e-13)
    # H maps every column into the same sector. Equality of projections alone
    # would not rule out couplings to its orthogonal complement.
    np.testing.assert_allclose(h @ BASIS, BASIS @ block, atol=1e-13)
    even = np.flatnonzero(POPCOUNT % 2 == 0)
    np.testing.assert_allclose(np.linalg.eigvalsh(h[np.ix_(even, even)])[0],
                               np.linalg.eigvalsh(block)[0], atol=1e-12)
    return old, block


def action(psi, chi):
    """Apply H to a physical vector by flipping each equally occupied pair."""
    v = np.asarray(psi)
    if v.shape != (256,):
        raise ValueError("Expected eight physical spins")
    moved = WIRES ^ PAIRS[:, None]
    active = POPCOUNT[moved] != POPCOUNT[None, :]
    return (POPCOUNT - 4)*v - (chi/7)*np.sum(v[moved] * active, axis=0)


@dataclass
class Source:
    cap: int
    index: np.ndarray
    chi: np.ndarray
    labels: np.ndarray
    states: np.ndarray
    energy: np.ndarray
    exact_energy: np.ndarray
    variance: np.ndarray
    fidelity: np.ndarray
    leakage: np.ndarray
    sweeps: np.ndarray
    converged: np.ndarray

    def at(self, chi=ANCHOR):
        matches = np.flatnonzero(np.isclose(self.chi, chi, atol=1e-12, rtol=0))
        if len(matches) != 1:
            raise ValueError("Coupling is not in this split")
        return int(matches[0])

    def save(self, path):
        """Store only numeric and fixed-width string arrays. No pickled objects."""
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            source = cls(**{name: data[name] for name in data.files})
        source.cap = int(source.cap)
        source.validate()
        return source

    def validate(self):
        f = LipkinFamily()
        if (self.states.shape != (len(self.index), 256) or not len(self.index)
                or not np.all(np.diff(self.index) > 0)
                or np.any((self.index < 0) | (self.index >= len(f.chi)))):
            raise ValueError("Expected ordered, distinct rows of the 81-state grid")
        np.testing.assert_array_equal(self.labels, f.labels[self.index])
        np.testing.assert_allclose(self.chi, f.chi[self.index], rtol=0, atol=1e-14)
        np.testing.assert_allclose(self.states[:, POPCOUNT % 2 == 1], 0., atol=1e-11)
        np.testing.assert_allclose(np.linalg.norm(self.states, axis=1), 1., rtol=0, atol=1e-11)
        np.testing.assert_allclose(self.exact_energy, f.energies[self.index], atol=1e-12)
        if np.any(self.energy < self.exact_energy - 1.e-10):
            raise ArithmeticError("Variational bound violated")


def prepare(cap, splits=("train",), sweeps=24):
    """Build only selected rows. DMRG never uses exact vectors in its sweeps."""
    if isinstance(splits, str):
        splits = (splits,)
    if not splits or not set(splits).issubset(SPLITS):
        raise ValueError("Check the split names")
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 0:
        raise ValueError("Use a positive integer cap or zero for exact states")
    f = LipkinFamily()
    idx = np.flatnonzero(np.isin(f.labels, splits))
    rows = []
    for j in idx:
        chi = f.chi[j]
        target = BASIS @ f.states[j]
        if cap:
            run = solve(model(chi), cap, sweeps=sweeps)
            state = np.real_if_close(to_vector(run.cores))
            if np.iscomplexobj(state):
                raise ValueError("The course staircase expects real state columns")
            count, stable = len(run.energies), run.converged
        else:
            state, count, stable = target, 0, True
        y = action(state, chi)
        energy = float(state @ y)
        if cap:
            np.testing.assert_allclose(energy, run.energy, rtol=0, atol=1e-10)
        # A residual norm avoids subtracting two nearly equal numbers.
        var = np.linalg.norm(y - energy*state)**2
        fidelity = abs(target @ state)**2
        leak = np.linalg.norm(state - BASIS @ (BASIS.T @ state))**2
        rows.append((state, energy, var, fidelity, leak, count, stable))
    vectors, energy, var, fidelity, leak, count, stable = map(np.asarray, zip(*rows))
    source = Source(cap, idx, f.chi[idx], f.labels[idx], vectors, energy,
                    f.energies[idx], var, fidelity, leak, count, stable)
    source.validate()
    return source


def check_loader(cap=2, chi=ANCHOR):
    """Return loss in the ideal sequential loader and residual bond probability."""
    cores = solve(model(chi), cap, sweeps=24).cores
    loaded, residual = sequential(cores)
    overlap = abs(np.vdot(to_vector(cores), loaded))**2
    return max(0., 1. - overlap), float(residual)


def energy_shots(psi, chi=ANCHOR, shots=1000, seed=5419):
    """Simulate three Pauli settings, shots per setting. Each draw is a full string.

    The returned SE uses the exact outcome law as a small-system control.
    The empirical SE uses only the observed strings, including covariances.
    """
    if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 2:
        raise ValueError("Need at least two independent shots per setting")
    if np.shape(psi) != (256,) or not np.isclose(np.linalg.norm(psi), 1, atol=1e-10, rtol=0):
        raise ValueError("Need a normalized physical vector")
    rng = np.random.default_rng(seed)
    h = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    magnet = N - 2*POPCOUNT
    pairs = (magnet**2-N)/2
    settings = [(np.eye(2), -magnet/2), (h, -chi*pairs/14),
                (h @ np.diag([1., -1j]), chi*pairs/14)]
    estimate = mean = variance = empirical = 0.
    for gate, scores in settings:
        v = np.asarray(psi)
        for _ in range(N):
            v = (gate @ v.reshape(2, -1)).T.ravel()
        probs = abs(v)**2
        probs /= probs.sum()
        center = probs @ scores
        outcomes = scores[rng.choice(len(v), size=shots, p=probs)]
        estimate += outcomes.mean()
        mean += center
        variance += probs @ (scores - center)**2 / shots
        empirical += outcomes.var(ddof=1) / shots
    np.testing.assert_allclose(mean, np.vdot(psi, action(psi, chi)).real, atol=1e-11)
    return dict(estimate=estimate, se=np.sqrt(empirical), mean=mean,
                expected_se=np.sqrt(variance), copies=3*shots)
