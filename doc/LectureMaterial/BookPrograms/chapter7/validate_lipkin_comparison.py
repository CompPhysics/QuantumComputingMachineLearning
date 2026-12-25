"""Independent checks for the four-doublet Lipkin laboratory, Chapters 4–7.

From this directory run python3 validate_lipkin_comparison.py.  The tests
use only NumPy and the supplied laboratory modules. They check amplitudes,
probabilities and work counts, without relying on a particular noisy ranking.
"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from itertools import combinations, product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import lipkin_comparison as lab
import lipkin_dynamics as dyn
import lipkin_vqe as var


# Construct the reference from four spin-1/2 operators, with qubit 0 leftmost.
def site(matrix, i):
    return np.kron(np.kron(np.eye(2**i), matrix), np.eye(2**(3-i)))


I = np.eye(16)
X, Y, Z = [[site(p, i) for i in range(4)] for p in (
    np.array([[0., 1.], [1., 0.]]), np.array([[0., -1j], [1j, 0.]]), np.diag([1., -1.]))]
JP = sum(X)/2 - 1j*sum(Y)/2
JM = JP.conj().T
FIELD = -sum(Z)
H = FIELD - (JP@JP + JM@JM)/6 - (JP@JM + JM@JP - 4*I)/8
PAIRS = tuple(combinations(range(4), 2))
XX = -7/24*sum(X[i]@X[j] for i, j in PAIRS)
YY = 1/24*sum(Y[i]@Y[j] for i, j in PAIRS)
ODD = [1, 2, 4, 7, 8, 11, 13, 14]


def evolution(generator, t):
    levels, eigenvectors = np.linalg.eigh(generator)
    return (eigenvectors * np.exp(-1j*t*levels)) @ eigenvectors.conj().T


def reference_step(dt, old=1., new=1.):
    """Diagonalize the matching sums independently of the simulator's bond gates."""
    matchings = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
    terms = []
    for layer in matchings:
        terms.append(sum((old if (i, j) == (0, 1) else new) *
                         (-7*X[i]@X[j] + Y[i]@Y[j])/24 for i, j in layer))
    U = evolution(terms[-1], dt)
    for G in (terms[1], terms[0], FIELD):
        half = evolution(G, dt/2)
        U = half @ U @ half
    return U


class DynamicsTests(unittest.TestCase):
    def test_collective_spin_and_dicke_block(self):
        assert_array_equal(dyn.REF, I[0])
        assert_allclose(dyn.H, H, atol=1e-14, rtol=0)
        assert_allclose(H, FIELD + XX + YY, atol=1e-14, rtol=0)
        S = dyn.SYMMETRIC
        assert_allclose(S.T @ S, np.eye(3), atol=1e-14)
        v = -np.sqrt(6)/3
        block = np.array([[-4., v, 0.], [v, -1., v], [0., v, 4.]])
        assert_allclose(H @ S, S @ block, atol=1e-14)
        self.assertAlmostEqual(np.linalg.eigvalsh(H)[0], np.linalg.eigvalsh(block)[0])
        self.assertAlmostEqual(np.linalg.eigvalsh(H)[0], -4.21287670, places=8)

    def test_prior_and_interlacing(self):
        def bounds(A):
            d = np.diag(A).real
            radius = np.sum(abs(A), axis=1) - abs(d)
            return np.min(d - radius), np.max(d + radius)
        assert_allclose(bounds(H), (-6., 6.))
        self.assertEqual(H[0, 0], -4.)
        lower, _ = bounds(H[1:, 1:])
        self.assertAlmostEqual(lower, -3.75)
        compression = np.linalg.eigvalsh(H[1:, 1:])[0]
        self.assertLessEqual(lower, compression)
        self.assertLessEqual(compression, np.linalg.eigvalsh(H)[1] + 1e-12)

    def test_strang_parity_and_permutation_symmetry(self):
        for dt in (.125, -.2):
            U = dyn.step(dt)
            assert_allclose(U, reference_step(dt), atol=2e-14, rtol=0)
            assert_allclose(dyn.step(-dt) @ U, I, atol=2e-14)
        # The physical step must retain components lost by a projection.
        psi = dyn.step(.25) @ I[0]
        assert_allclose(psi[ODD], 0., atol=1e-14)
        spin2 = (sum(X)@sum(X) + sum(Y)@sum(Y) + sum(Z)@sum(Z))/4
        # In this parity sector P_{J=2}=J²(J²−2I)/24 for four spins.
        outside = psi - (spin2 @ (spin2 - 2*I) @ psi)/24
        self.assertGreater(np.linalg.norm(outside), 1e-8)
        assert_allclose(dyn.leakage(psi), np.linalg.norm(outside)**2, rtol=1e-10)

    def test_seed_and_growth(self):
        seed = dyn.seed()
        assert_allclose(np.linalg.norm(seed), 1., atol=1e-14)
        assert_array_equal(np.flatnonzero(abs(seed) > 1e-12), [0, 12])
        block = -Z[0] - Z[1] + (-7*X[0]@X[1] + Y[0]@Y[1])/24
        assert_allclose(block @ seed, np.linalg.eigvalsh(block)[0] * seed, atol=1e-14)
        self.assertEqual(dyn.SEED_CNOT, 1)
        self.assertEqual(dyn.RAMP_CNOT, 10*3)
        self.assertEqual(dyn.CONTROLLED_CNOT, 2*4*2 + 10*2*4)
        T, n = 3., 7
        for prepare in (dyn.ramp, dyn.growth):
            psi = seed if prepare is dyn.growth else I[0]
            for k in range(n):
                s = (1 - np.cos(np.pi*(k+.5)/n))/2
                old = 1. if prepare is dyn.growth else s
                psi = reference_step(T/n, old, s) @ psi
            assert_allclose(prepare(T, n), psi, atol=3e-14, rtol=0)
            with self.assertRaises(ValueError):
                prepare(T, 0)


class MeanCounts:
    """Expected counts in place of random outcomes, keeping the call order."""
    def __init__(self):
        self.calls = []

    def multinomial(self, shots, probabilities):
        self.calls.append((shots, probabilities.copy()))
        return shots * probabilities


class MeasurementTests(unittest.TestCase):
    def test_grouped_readout(self):
        rng = np.random.default_rng(89)
        psi = rng.normal(size=(7, 16)) + 1j*rng.normal(size=(7, 16))
        psi /= np.linalg.norm(psi, axis=1)[:, None]
        draws = MeanCounts()
        estimates = var.measure(psi, 97, draws)
        expected = np.einsum('bi,ij,bj->b', psi.conj(), H, psi).real
        assert_allclose(estimates, expected, atol=2e-14, rtol=0)
        self.assertEqual([n for n, _ in draws.calls], [97, 97, 97])
        hadamard = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
        for basis, (_, p) in zip((np.eye(2), hadamard, hadamard @ np.diag([1., -1j])), draws.calls):
            pair = np.kron(basis, basis)
            amplitudes = np.kron(pair, pair) @ psi.T
            assert_allclose(p, np.abs(amplitudes.T)**2, atol=2e-14, rtol=0)

    def test_hva_in_chapter_order(self):
        angles = np.random.default_rng(91).normal(size=(8, 3))
        states = var.ansatz(angles)
        for (x, y, z), psi in zip(angles, states):
            expected = evolution(FIELD, z) @ evolution(YY, y) @ evolution(XX, x) @ I[0]
            assert_allclose(psi, expected, atol=2e-14, rtol=0)
        assert_allclose(dyn.leakage(states), 0., atol=1e-25)
        self.assertEqual(var.CNOT_PER_ANSATZ, 2*6*2)

    def test_one_coordinate_harmonics(self):
        """Each fitted polynomial must interpolate exact energies off the sample grid."""
        theta = np.array([.7, -2.1, -.5])

        def energies(j, changes):
            angles = np.tile(theta, (len(changes), 1))
            angles[:, j] += changes/var._SCALE[j]
            states = var.ansatz(angles)
            return np.einsum("bi,ij,bj->b", states.conj(), H, states).real

        for j, (shifts, grid, weights) in enumerate(var._SETTINGS):
            self.assertEqual(len(shifts), (9, 9, 3)[j])
            fitted = energies(j, shifts) @ weights
            assert_allclose(fitted, energies(j, grid), atol=3e-14, rtol=0)


class SpectroscopyTests(unittest.TestCase):
    def test_median_hit_probability_by_enumeration(self):
        # Unsorted signed energies with both endpoints of the hit interval.
        grid = np.array([0., -.75, .25, -.25, .5])
        weights = np.array([.1, .2, .3, .1, .3])
        for n in (1, 3, 5):
            outcomes = np.array(list(product(range(len(grid)), repeat=n)))
            hits = abs(np.median(grid[outcomes], axis=1)) <= .25
            expected = weights[outcomes[hits]].prod(axis=1).sum()
            actual = lab.median_hit_probability(grid, weights, 0., n, .25)
            self.assertAlmostEqual(actual, expected, places=13)
        with self.assertRaises(ValueError):
            lab.median_hit_probability(grid, weights, 0., repeats=2)

    def test_clock_sweep_and_half_bin_shift(self):
        exact = np.linalg.eigvalsh(H)[0]
        shifts = np.array([-.5, 0., .25, .5])
        for bits in (8, 10):
            # For one reading, sum the coherent amplitudes directly at
            # the few labels inside the tolerance band for each origin.
            n = 2**bits
            t = lab.TAU*np.arange(n)
            history = lab.time_states(n)
            expected = []
            for shift in shifts:
                grid = (np.arange(1-n//2, 1+n//2) + shift)*14/n
                accepted = grid[abs(grid - exact) <= .01]
                branch = np.exp(1j*np.outer(accepted, t)) @ history / n
                expected.append(np.sum(abs(branch)**2)/(np.sum(abs(history)**2)/n))
            assert_allclose(lab.clock_sweep(bits, shifts, repeats=1), expected,
                            atol=2e-12, rtol=0)
        coarse = lab.clock_sweep(8, shifts)
        self.assertGreater(coarse[1], .999)
        assert_allclose(coarse[[0, -1]], 0., atol=1e-13)
        self.assertTrue(np.all(lab.clock_sweep(10, shifts) > .99))

    def test_fourier_peak_and_signed_clock(self):
        class Expected:
            @staticmethod
            def binomial(shots, p, size):
                return np.broadcast_to(shots*p, size)

        result = lab.time_series(1, Expected(), samples=96, shots=5)
        self.assertEqual(result["steps"], 5*8*95*96)
        self.assertEqual(result["shots"], 2*5*95)
        assert_allclose(result["grid"][[0, -1]], [-6., -4.])
        raw = np.linalg.eigvals(dyn.step(lab.DT))
        digital = np.min(-np.angle(raw)/lab.DT)
        self.assertLess(abs(result["energy"][0] - digital), .001)
        grid, prob = lab.clock(10)
        self.assertLess(abs(grid[np.argmax(prob)] - digital), .007)
        assert_allclose(grid[[0, 1, 1023]], [0., -14/1024, 14/1024])
        with self.assertRaises(ValueError):
            lab.qpe(5, np.random.default_rng(1), repeats=4)

    def test_rodeo_and_qpe_acceptance(self):
        conditional = lab.protocol._zero_probabilities(lab.DT)
        self.assertEqual(conditional.shape, (10, 257))
        self.assertTrue(np.all((conditional >= 0.) & (conditional <= 1.)))
        # Compute the coherent sum directly, without using the FFT or a
        # product of conditional probabilities. Check all 257 candidates.
        candidates = np.linspace(-6., -4., 257)
        for bits in (4, 6, 8, 10):
            n = 2**bits
            time = lab.TAU * np.arange(n)
            history = lab.time_states(n)
            branch = np.exp(1j*np.outer(candidates, time)) @ history / n
            direct = np.sum(np.abs(branch)**2, axis=1)
            assert_allclose(conditional[:bits].prod(axis=0), direct, atol=2e-12, rtol=0)
            energy, p = lab.clock(bits)
            idx = np.rint(128*(energy + 6.)).astype(int)
            common = (idx >= 0) & (idx <= 256) & (abs(128*(energy + 6.) - idx) < 1.e-10)
            self.assertTrue(np.any(common))
            # The clock renormalizes its full distribution. Parseval gives
            # that normalization even after small drift over 8,184 steps.
            mass = np.sum(abs(history)**2)/n
            self.assertLess(abs(mass - 1.), 1e-10)
            assert_allclose(p[common], direct[idx[common]]/mass, atol=2e-12, rtol=0)
            self.assertAlmostEqual(p.sum(), 1., places=12)

    def test_costs_for_early_exit_and_full_scan(self):
        class Fixed:
            def __init__(self, success):
                self.success = success

            def binomial(self, live, probabilities):
                return live if self.success else np.zeros_like(live)

            def random(self, shape):
                # Break ties at the center so no candidate is clipped.
                out = np.zeros(shape)
                out[:, shape[1]//2] = .5
                return out

        for full in (False, True):
            out = lab.scan(1, Fixed(full), probes=3, record=True)
            widths = [5, 9, 9, 9]
            self.assertEqual([len(r["energies"]) for r in out["trace"]], widths)
            self.assertEqual(out["energy"][0], -5.)
            lengths = [4, 6, 8, 10] if full else [1]*4
            steps = 3*sum(w * 8*(2**m - 1) for w, m in zip(widths, lengths))
            self.assertEqual(out["shots"][0], 3*sum(widths))
            self.assertEqual(out["cycles"][0], 3*np.dot(widths, lengths))
            self.assertEqual(out["steps"][0], steps)
            self.assertEqual(out["cnots"][0], 96*steps)
            self.assertEqual(out["max_steps"][0], 8184 if full else 8)


class ComparisonTests(unittest.TestCase):
    def test_six_costs_and_independent_validation(self):
        settings = dict(trials=5, seed=75, readout=13, samples=9, quadrature_shots=3,
                        bits=5, repeats=3, schedule=(128, 256), probes=2, duration=3., slices=8)
        data = lab.run(**settings)
        self.assertEqual(set(data), {"Fourier", "QPE", "Rodeo", "Ramp", "Growth", "VQE"})
        replay = lab.run(**settings)
        for name, row in data.items():
            self.assertEqual(row["energy"].shape, (5,))
            assert_array_equal(row["energy"], replay[name]["energy"])
            self.assertTrue(np.all(row["max_cnots"] <= row["cnots"]))
        for name, seed in (("Ramp", 0), ("Growth", 1)):
            self.assertEqual(data[name]["cnots"], 39 * (8*30 + seed))
            self.assertEqual(data[name]["ramp_time"], 39*3.)
        training = 3*(9+9+3)*sum(settings["schedule"])
        self.assertEqual(data["VQE"]["training"], training)
        self.assertEqual(data["VQE"]["cnots"], 24*(training + 39))
        # Changing the fresh readout budget must not change trained states.
        changed = lab.run(**dict(settings, readout=17))
        assert_array_equal(data["VQE"]["states"], changed["VQE"]["states"])
        self.assertEqual(data["Fourier"]["cnots"], 96*3*8*9*8)
        self.assertEqual(data["QPE"]["cnots"], 3*(96*8*31 + 5*4))
        assert_array_equal(data["Rodeo"]["cnots"], 96*data["Rodeo"]["steps"])
        for name in ("Fourier", "QPE", "Rodeo"):
            assert_allclose(data[name]["controlled_time"], lab.DT*data[name]["steps"])

    def test_csv_summaries_include_all_trials(self):
        data = lab.run(trials=5, seed=154, readout=31, schedule=(16,), bits=5, samples=8)
        with TemporaryDirectory() as folder:
            summary, raw = (Path(folder)/name for name in ("summary.csv", "raw.csv"))
            lab.write_csv(lab.score(data), summary)
            lab.write_trials(data, raw)
            with summary.open(newline="") as f:
                rows = list(csv.DictReader(f))
            with raw.open(newline="") as f:
                trials = list(csv.DictReader(f))
        self.assertEqual(len(trials), 30)
        self.assertEqual([r["method"] for r in rows], list(data))
        for row in rows:
            batch = [t for t in trials if t["method"] == row["method"]]
            self.assertEqual(len(batch), 5)
            self.assertEqual(sum(int(t["hit"]) for t in batch), int(row["hits"]))
            self.assertAlmostEqual(np.mean([float(t["cnots"]) for t in batch]), float(row["cnots"]))

    def test_scoring_and_intervals(self):
        errors = np.array([-.125, 0., .125, .25])
        energies = np.linalg.eigvalsh(dyn.H)[0] + errors
        record = dict(energy=energies, shots=10, cnots=[1, 3, 5, 7], max_cnots=1,
                      ramp_time=0., controlled_time=0.)
        row, = lab.score({"check": record}, tolerance=.125)
        self.assertEqual(row["hits"], 3)
        self.assertEqual(row["cnots"], 4.)
        self.assertAlmostEqual(row["rmse"], np.linalg.norm(errors)/2)
        self.assertAlmostEqual(row["bias"], errors.mean())
        self.assertAlmostEqual(row["mae"], np.mean(abs(errors)))
        assert_allclose(lab.wilson(0, 10), [0., .2775327998628892], atol=1e-15)
        assert_allclose(lab.wilson(10, 10), [.7224672001371107, 1.], atol=1e-15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
