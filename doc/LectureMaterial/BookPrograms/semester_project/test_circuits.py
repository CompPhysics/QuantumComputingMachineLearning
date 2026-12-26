"""Cross-check the three projects against direct matrices and Fourier transforms."""
import unittest

import numpy as np

import circuits
from families import NAMES, diagonal, grid, model, sector
from dmrg_models import matrix


def reference(name):
    """Independent MPO expansion, in the physical site order."""
    m = model(name, grid(name)[24])
    keep = sector(name)
    h = matrix(m.mpo)[np.ix_(keep, keep)]
    product = np.eye(256)[np.ravel_multi_index(m.start, [m.d]*m.L)]
    return h, product, keep


class CircuitTests(unittest.TestCase):
    def test_variational_bound_and_nontrivial_layer(self):
        for name in NAMES:
            with self.subTest(model=name):
                h, x, keep = reference(name)
                e, u = np.linalg.eigh(h)
                for state in (x, 1j*x):
                    r = circuits.vqe_step(name, state)
                    self.assertEqual(r["evaluations"], 161)
                    self.assertLess(r["energy"], r["initial"])
                    self.assertGreaterEqual(r["energy"], e[0] - 1.e-11)
                    y = r["state"][keep]
                    self.assertAlmostEqual(np.linalg.norm(y), 1.)
                    self.assertAlmostEqual(np.vdot(y, h@y), r["energy"])
                full = np.zeros(256)
                full[keep] = u[:, 0]
                unchanged = circuits.vqe_step(name, full, angles=[-.3, .25])
                self.assertEqual(unchanged["theta"], 0.)
                self.assertAlmostEqual(unchanged["energy"], e[0])

    def test_first_order_amplitudes(self):
        # At zero angle each directed transfer generates precisely the
        # off-diagonal action of H on the seed, divided by its coefficient.
        for name, amp in (("pairing", -.5), ("heisenberg", .5), ("hubbard", -1.)):
            h, x, keep = reference(name)
            eps = -np.sign(amp)*1.e-7
            y = circuits.vqe_step(name, x, [eps])["state"]
            expected = (h - np.diag(h.diagonal())) @ x[keep] / amp
            np.testing.assert_allclose((y-x)[keep]/eps, expected, atol=1.e-6)

    def test_three_settings_for_complex_inputs(self):
        rng = np.random.default_rng(671)
        for name in NAMES:
            h, _, keep = reference(name)
            state = np.zeros(256, complex)
            state[keep] = rng.normal(size=len(h)) + 1j*rng.normal(size=len(h))
            state /= np.linalg.norm(state)
            r = circuits.energy_shots(name, state, shots=403)
            x = state[keep]
            self.assertAlmostEqual(r["mean"], np.vdot(x, h@x))
            self.assertEqual(r["copies"], 3*403)
            self.assertEqual(r, circuits.energy_shots(name, state, shots=403))

    def test_hubbard_matching_variance(self):
        # Split the full Hamiltonian into its diagonal and two matching
        # matrices. Evaluate setting variances directly on the input state.
        h, _, keep = reference("hubbard")
        rng = np.random.default_rng(675)
        x = rng.normal(size=len(h))
        x /= np.linalg.norm(x)
        state = np.zeros(256)
        state[keep] = x
        flip = keep[:, None] ^ keep[None, :]
        even = np.where(np.isin(flip, [0xa0, 0x50, 0x0a, 0x05]), h, 0.)
        z = np.diag(h.diagonal())
        var = sum(np.linalg.norm(a @ x - (x @ a @ x)*x)**2 for a in (z, even, h-even-z))
        r = circuits.energy_shots("hubbard", state, shots=71)
        self.assertAlmostEqual(71*r["expected_se"]**2, var)

    def test_quench_and_order(self):
        for name in NAMES:
            h, x, keep = reference(name)
            e, u = np.linalg.eigh(h)
            y = u @ ((u.T @ x[keep]) * np.exp(-1j*e))
            a = circuits.quench(name, x, 16)
            b = circuits.quench(name, x, 32)
            self.assertAlmostEqual(b["exact"], diagonal(name)[keep] @ abs(y)**2)
            self.assertAlmostEqual(b["trotter"], diagonal(name) @ abs(b["state"])**2)
            self.assertAlmostEqual(b["infidelity"], 1-abs(np.vdot(y, b["state"][keep]))**2)
            self.assertTrue(3.8 < a["error"]/b["error"] < 4.2)
            self.assertTrue(15. < a["infidelity"]/b["infidelity"] < 17.)
            self.assertEqual(b["pair_gates"], 32 * (55 if name == "pairing" else 15))

    def test_spectrum_via_inverse_fourier_transform(self):
        for name in NAMES:
            h, x, keep = reference(name)
            e, u = np.linalg.eigh(h)
            weights = abs(u.T @ x[keep])**2
            m = 2**10
            phase = -(e+12) / 64
            clock = np.exp(2j*np.pi*phase[:, None]*np.arange(m))
            power = abs(np.fft.fft(clock)/m)**2 * weights[:, None]
            bins = -12 + 64*((-np.arange(m)) % m)/m
            nearest = np.argmin(abs(bins-e[0]))
            result = circuits.spectral(name, x, bits=10, tolerance=.12)
            self.assertAlmostEqual(power.sum(), 1.)
            self.assertAlmostEqual(result["nearest"], power[:, nearest].sum())
            self.assertAlmostEqual(result["clock_fidelity"], power[0, nearest]/result["nearest"])
            self.assertAlmostEqual(result["hit"], power[:, abs(bins-e[0]) <= .12].sum())
            self.assertAlmostEqual(result["qpe_time"], 2*np.pi*(m-1)/64)
            self.assertEqual(result["nearest_energy"], bins[nearest])

    def test_score_and_conditional_filter(self):
        for name in NAMES:
            h, x, keep = reference(name)
            e, u = np.linalg.eigh(h)
            times = [.3, -.5, 1.6, 2.3]
            r = circuits.spectral(name, x, times=times, detuning=.43)
            y, count, duration = x[keep], 0., 0.
            for t in times:
                count += np.linalg.norm(y)**2
                duration += abs(t)*np.linalg.norm(y)**2
                unitary = (u * np.exp(-1j*(e-e[0]-.43)*t)) @ u.T
                y = (y + unitary @ y)/2
            p = np.linalg.norm(y)**2
            self.assertAlmostEqual(r["survival"], p)
            self.assertAlmostEqual(r["fidelity"], abs(u[:, 0] @ y)**2 / p)
            self.assertAlmostEqual(r["attempts"], 1/p)
            self.assertAlmostEqual(r["cycles"], count/p)
            self.assertAlmostEqual(r["rodeo_time"], duration/p)
            np.testing.assert_allclose(r["state"][keep], y/np.sqrt(p), atol=1.e-12)

    def test_input_guards_and_report_shape(self):
        for name in NAMES:
            _, x, _ = reference(name)
            with self.assertRaises(ValueError):
                circuits.vqe_step(name, np.eye(256)[0])
            with self.assertRaises(ValueError):
                circuits.quench(name, x, 0)
            with self.assertRaises(ValueError):
                circuits.energy_shots(name, x, shots=1)
            with self.assertRaises(ValueError):
                circuits.spectral(name, x, bits=0)
            rows = circuits.physics(name, {"product": x})
            self.assertEqual([len(table) for table in rows], [1, 6, 3, 5])


if __name__ == "__main__":
    unittest.main()
