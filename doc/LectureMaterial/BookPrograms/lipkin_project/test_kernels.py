"""Independent checks for the Lipkin occupation experiment. Run with unittest."""
import unittest

import numpy as np

from project_kernels import compare_kernels, fit_kernel, occupation, SPLITS


class KernelTests(unittest.TestCase):
    def setUp(self):
        zero, full = np.eye(256)[[0, 255]]
        self.train = np.stack([zero, full])
        self.val = ((zero + full) / np.sqrt(2))[None, :]
        self.states = np.vstack((self.train, self.val, zero, full, self.val))
        self.labels = np.array(["train", *SPLITS])
        self.targets = np.array([0., 1., .5, 0., 1., .5])

    def test_physical_readout(self):
        # The occupation counts ones, including correlated bit strings.
        np.testing.assert_allclose(occupation(np.eye(256)[[0, 1, 7, 255]]),
                                   [0., 1/8, 3/8, 1.])
        rows = compare_kernels(self.states, self.labels, self.targets, shots=100)
        self.assertAlmostEqual(rows["direct"]["rmse"]["validation"], 0.)
        # The entire eight-bit sample gives zero or one, each with probability 1/2.
        self.assertAlmostEqual(rows["shots"]["rmse"]["validation"], .05)

    def test_preparation_bias_does_not_average_away(self):
        self.targets[-1] = .3
        rows = compare_kernels(self.states, self.labels, self.targets, shots=100)
        self.assertAlmostEqual(rows["shots"]["rmse"]["extrapolation"]**2,
                               .2**2 + .25/100)

    def test_orthogonal_training_vectors(self):
        # K = I. The positive training example has coefficient 1/(1+lambda).
        fit = fit_kernel(self.train, [0., 1.], self.val, [.5], ridges=(2., .25))
        self.assertEqual(fit.ridge, .25)
        np.testing.assert_allclose(fit.alpha, [0., .8])
        np.testing.assert_allclose(fit.predict(self.val), [.4])
        self.assertAlmostEqual(fit.validation_rmse, .1)
        np.testing.assert_allclose(fit.fidelity_sd(self.val, 100), [.04])

    def test_readout_cost_changes_the_choice(self):
        args = (self.train, [0., 1.], self.val, [.5])
        noiseless = fit_kernel(*args, ridges=(.01, 1.))
        sampled = fit_kernel(*args, ridges=(.01, 1.), shots_per_pair=1)
        self.assertEqual(noiseless.ridge, .01)
        self.assertEqual(sampled.ridge, 1.)
        # Only the second coefficient is nonzero (1/2). One shot gives
        # predictions of 0 and 1/2 with equal probability.
        self.assertAlmostEqual(sampled.validation_rmse**2, .5 * .5**2)
        with self.assertRaises(ValueError):
            fit_kernel(*args, kernel="linear", shots_per_pair=1)

    def test_relative_phase_distinguishes_kernels(self):
        # Orthogonal states with identical bit-string populations.
        minus = self.val.copy()
        minus[0, -1] *= -1
        args = (self.val, [1.], minus, [0.])
        fidelity = fit_kernel(*args, "fidelity", ridges=(.5,))
        linear = fit_kernel(*args, "linear", ridges=(.5,))
        np.testing.assert_allclose(fidelity.predict(minus), [0.], atol=1.e-14)
        np.testing.assert_allclose(linear.predict(minus), [.5])

    def test_independent_global_phases(self):
        phases = np.exp(1j * np.arange(len(self.labels))[:, None])
        a = compare_kernels(self.states, self.labels, self.targets)
        b = compare_kernels(self.states*phases, self.labels, self.targets)
        for method in ("linear", "fidelity", "direct"):
            np.testing.assert_allclose(a[method]["prediction"], b[method]["prediction"])

    def test_holdouts_cannot_change_selection(self):
        before = compare_kernels(self.states, self.labels, self.targets)
        self.targets[3:] = [.4, .2, .1]
        self.states[3:] = self.val
        after = compare_kernels(self.states, self.labels, self.targets)
        for method in ("linear", "fidelity"):
            self.assertEqual(before[method]["ridge"], after[method]["ridge"])
            np.testing.assert_allclose(before[method]["prediction"][:3],
                                       after[method]["prediction"][:3])

    def test_bad_inputs(self):
        for bad in (np.eye(5), self.train * 2):
            with self.assertRaises(ValueError):
                occupation(bad)
        for shots in (0, 2.5, False):
            with self.assertRaises(ValueError):
                compare_kernels(self.states, self.labels, self.targets, shots)
        with self.assertRaises(ValueError):
            fit_kernel(self.train, [0., 1.], self.val, [.5], ridges=(0.,))


if __name__ == "__main__":
    unittest.main()
