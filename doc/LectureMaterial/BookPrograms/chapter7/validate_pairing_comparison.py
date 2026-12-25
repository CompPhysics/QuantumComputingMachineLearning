"""Run with python3 validate_pairing_comparison.py in the portable lab.

Only NumPy and the five pairing modules are needed. These checks use explicit
four-qubit gates, known probabilities and small seeded trials. The tests
make no assumptions about the ranking of stochastic estimates.
"""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import pairing_comparison as comparison
import pairing_dynamics as dynamics
import pairing_rodeo as rodeo
import pairing_spectra as spectra
import pairing_vqe as variational


# Occupations |1100>, |1010>, |1001>, |0110>, |0101>, |0011>.
INDICES = [12, 10, 9, 6, 5, 3]
H = np.array([
    [ 1., -.5, -.5, -.5, -.5,  0.],
    [-.5,  3., -.5, -.5,  0., -.5],
    [-.5, -.5,  5.,  0., -.5, -.5],
    [-.5, -.5,  0.,  5., -.5, -.5],
    [-.5,  0., -.5, -.5,  7., -.5],
    [ 0., -.5, -.5, -.5, -.5,  9.],
])


def four_qubit_step(dt, old, new):
    """Independent 16-state reference using single-site phases and XX, YY gates."""
    one = np.eye(2)
    X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]])
    D = np.eye(1)
    for p in range(4):
        g = old if p < 2 else new
        phase = np.exp(-0.5j * dt * (2*p - g/2))
        D = np.kron(D, np.diag([1., phase]))
    first = [(0, 1), (2, 3)]
    second = [(0, 2), (1, 3)]
    middle = [(0, 3), (1, 2)]
    U = D
    for layer in (first, second, middle, second, first):
        duration = dt if layer == middle else dt/2
        for p, q in layer:
            theta = duration * (old if q < 2 else new) / 4
            for P in (X, Y):
                string = np.eye(1)
                for site in range(4):
                    string = np.kron(string, P if site in (p, q) else one)
                U = np.cos(theta)*U + 1j*np.sin(theta)*(string @ U)
    return D @ U


class DynamicsTests(unittest.TestCase):
    def test_pair_basis_and_hamiltonian(self):
        self.assertEqual(dynamics.BASIS, ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
        assert_array_equal(dynamics.REF, [1., 0., 0., 0., 0., 0.])
        assert_array_equal(dynamics.H, H)
        free = np.diag([2., 4., 6., 6., 8., 10.])
        assert_allclose(dynamics.hamiltonian(.25), .75*free + .25*H)
        self.assertAlmostEqual(np.linalg.eigvalsh(H)[0], .63554847, places=8)

    def test_strang_with_absolute_phase(self):
        for dt, g in ((.125, 1.), (-.25, .4), (.1, 0.)):
            with self.subTest(dt=dt, g=g):
                U = dynamics.step(dt, g)
                reference = four_qubit_step(dt, g, g)
                assert_allclose(U, reference[np.ix_(INDICES, INDICES)], atol=2e-14, rtol=0)
                assert_allclose(U.conj().T @ U, np.eye(6), atol=2e-14)
                assert_allclose(dynamics.step(-dt, g), U.conj().T, atol=2e-14)
        self.assertEqual(dynamics.CONTROLLED_CNOT, 2*4*2 + 10*2*4)
        self.assertEqual(dynamics.RAMP_CNOT, 10*3)

    def test_smooth_paths(self):
        T, n = 5., 8
        for prepare in (dynamics.ramp, dynamics.growth):
            with self.subTest(path=prepare.__name__):
                psi = np.eye(16)[12]
                for j in range(n):
                    s = (1 - np.cos(np.pi*(j + .5)/n))/2
                    old = 1. if prepare is dynamics.growth else s
                    psi = four_qubit_step(T/n, old, s) @ psi
                assert_allclose(prepare(T, n), psi[INDICES], rtol=0, atol=1e-13)
                self.assertAlmostEqual(np.linalg.norm(prepare()), 1.)
                with self.assertRaises(ValueError):
                    prepare(steps=0)


class MeasurementTests(unittest.TestCase):
    def test_grouped_readout_for_complex_states(self):
        class MeanCounts:
            """Replace sampling by expected counts to check the estimator exactly."""
            def __init__(self):
                self.calls = []

            def multinomial(self, shots, probabilities):
                self.calls.append((shots, probabilities.copy()))
                return shots * probabilities

        rng = np.random.default_rng(256)
        psi = rng.normal(size=(7, 6)) + 1j*rng.normal(size=(7, 6))
        psi /= np.linalg.norm(psi, axis=1)[:, None]
        draws = MeanCounts()
        measured = variational.measure(psi, 23, draws)
        exact = np.einsum("bi,ij,bj->b", psi.conj(), H, psi).real
        assert_allclose(measured, exact, rtol=0, atol=1e-14)
        self.assertEqual([n for n, _ in draws.calls], [23, 23, 23])
        # Independent readouts have identical X and Y laws on weight two.
        z, x, y = [p for _, p in draws.calls]
        self.assertEqual(x.shape, (7, 16))
        assert_allclose(x, y)
        assert_allclose(z, np.abs(psi)**2)
        with self.assertRaises(ValueError):
            variational.measure(2*psi, 10, rng)

    def test_pair_transfers_and_training_budget(self):
        probes = np.vstack((np.zeros(4), np.pi/2*np.eye(4)))
        # The first transfer moves the pair on 0 to 2, leaving 1 occupied.
        expected = np.eye(6)[[0, 3, 4, 1, 2]]
        assert_allclose(variational.ansatz(probes), expected, atol=1e-15)
        psi, training = variational.vqe(5, np.random.default_rng(91))
        assert_allclose(np.linalg.norm(psi, axis=1), 1., atol=1e-14)
        self.assertEqual(training, 4 * 5 * 3 * sum(variational.TRAINING_SCHEDULE))


class SpectroscopyTests(unittest.TestCase):
    def test_fourier_sampling_and_sign(self):
        class MeanBinomial:
            def binomial(self, shots, p, size):
                return np.broadcast_to(shots*p, size)

        n, shots = 64, 3
        data = spectra.time_series(2, MeanBinomial(), samples=n, shots=shots)
        self.assertEqual(data["shots"], 2*shots*(n-1))
        self.assertEqual(data["steps"], 2*shots*8*sum(range(n)))
        self.assertEqual(data["max_steps"], 8*(n-1))
        # The inferred energy is that of the split propagator, including its phase.
        phases = np.linalg.eigvals(dynamics.step(spectra.DT))
        bottom = np.min(-np.angle(phases)/spectra.DT)
        assert_allclose(data["energy"], bottom, atol=.001, rtol=0)

    def test_qpe_rodeo_same_passband(self):
        self.assertAlmostEqual(spectra.DT, rodeo.DT)
        conditional = rodeo._zero_probabilities(rodeo.DT)
        for bits in (6, 8, 10):
            with self.subTest(bits=bits):
                grid, probability = spectra.clock(bits)
                self.assertAlmostEqual(probability.sum(), 1.)
                self.assertTrue(np.all(probability >= 0))
                # Compare one QPE bin with a fresh yes/no scan at that energy.
                labels = np.rint(grid*128).astype(int)
                common = (abs(labels) <= 128) & np.isclose(grid*128, labels)
                self.assertGreater(common.sum(), 5)
                acceptance = np.prod(conditional[:bits], axis=0)
                assert_allclose(probability[common], acceptance[128+labels[common]],
                                atol=2e-12, rtol=0)
                # Check the sign of the clock energy with a direct coherent sum.
                j = np.argmax(probability)
                t = spectra.TAU * np.arange(2**bits)
                branch = np.exp(1j*grid[j]*t) @ spectra.time_states(len(t)) / len(t)
                self.assertAlmostEqual(probability[j], np.vdot(branch, branch).real, places=11)

    def test_scan_counts_include_rejecting_cycle(self):
        class FixedResults:
            def __init__(self, survive):
                self.survive = survive

            def binomial(self, live, probability):
                return live if self.survive else np.zeros_like(live)

            def random(self, shape):
                # Force ties to resolve at the center, avoiding clipped grids.
                tie = np.zeros(shape)
                tie[:, shape[1]//2] = .5
                return tie

        probes = 3
        for survive in (False, True):
            data = rodeo.scan(1, FixedResults(survive), probes=probes, record=True)
            widths = [len(row["energies"]) for row in data["trace"]]
            self.assertEqual(widths, [5, 9, 9, 9])
            shots = probes*sum(widths)
            lengths = (4, 6, 8, 10) if survive else (1, 1, 1, 1)
            steps = probes*sum(w*8*(2**m-1) for w, m in zip(widths, lengths))
            self.assertEqual(data["shots"][0], shots)
            self.assertEqual(data["cycles"][0], probes*np.dot(widths, lengths))
            self.assertEqual(data["accepted"][0], shots if survive else 0)
            self.assertEqual(data["steps"][0], steps)
            self.assertEqual(data["max_steps"][0], 8*(2**max(lengths)-1))
            self.assertEqual(data["cnots"][0], 96*steps)
            self.assertAlmostEqual(data["time"][0], rodeo.DT*steps)


class ComparisonTests(unittest.TestCase):
    @staticmethod
    def experiment():
        return comparison.run(trials=5, seed=41, readout=13, samples=9,
                              quadrature_shots=3, bits=5, repeats=3, schedule=(12, 9),
                              probes=2, duration=3., slices=8)

    def test_resource_totals_and_reproducibility(self):
        data, repeat = self.experiment(), self.experiment()
        self.assertEqual(set(data), {"Fourier", "QPE", "Rodeo", "VQE", "Ramp", "Growth"})
        for name, row in data.items():
            self.assertEqual(row["energy"].shape, (5,))
            for key in ("energy", "shots", "cnots", "max_cnots"):
                assert_array_equal(row[key], repeat[name][key])
            self.assertTrue(np.all(row["max_cnots"] <= row["cnots"]))
        for name in ("Ramp", "Growth"):
            self.assertEqual(data[name]["shots"], 3*13)
            self.assertEqual(data[name]["cnots"], 3*13*8*30)
            self.assertEqual(data[name]["ramp_time"], 3*13*3.)
        training = 3*5*4*(12+9)
        self.assertEqual(data["VQE"]["training"], training)
        self.assertEqual(data["VQE"]["shots"], training + 3*13)
        self.assertEqual(data["VQE"]["cnots"], (training + 3*13)*16)
        self.assertEqual(data["Fourier"]["cnots"], 96*3*8*9*8)
        self.assertEqual(data["QPE"]["shots"], 3)
        self.assertEqual(data["QPE"]["max_cnots"], 96*8*31 + 5*4)
        self.assertEqual(data["QPE"]["cnots"], 3*(96*8*31 + 5*4))
        for name in ("Fourier", "QPE", "Rodeo"):
            row = data[name]
            assert_allclose(row["controlled_time"], spectra.DT*row["steps"])
        assert_array_equal(data["Rodeo"]["cnots"], 96*data["Rodeo"]["steps"])

    def test_wilson_endpoints_and_scoring(self):
        assert_allclose(comparison.wilson(0, 10), [0., .2775327998628892], atol=1e-15)
        assert_allclose(comparison.wilson(10, 10), [.7224672001371107, 1.], atol=1e-15)
        with self.assertRaises(ValueError):
            comparison.wilson(11, 10)
        # Binary fractions give exactly representable offsets at the threshold.
        exact = np.linalg.eigvalsh(H)[0]
        errors = np.array([-.125, 0., .125, .25])
        record = dict(energy=exact+errors, shots=1, cnots=[2, 2, 2, 6],
                      max_cnots=[1, 1, 1, 4], ramp_time=0., controlled_time=0.)
        row, = comparison.score({"test": record}, tolerance=.125)
        self.assertEqual(row["hits"], 3)
        self.assertEqual(row["success"], .75)
        self.assertAlmostEqual(row["bias"], .0625)
        self.assertAlmostEqual(row["mae"], .125)
        self.assertAlmostEqual(row["rmse"], np.linalg.norm(errors)/2)
        self.assertEqual(row["cnots"], 3.)
        self.assertEqual(row["max_cnots"], 4)
        with self.assertRaises(ValueError):
            comparison.score({"test": record}, tolerance=-.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
