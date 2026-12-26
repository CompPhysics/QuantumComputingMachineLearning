"""Checks for the Lipkin project using direct collective-spin and FFT formulas."""
from itertools import combinations
import unittest

import numpy as np

from project_dynamics import hamiltonian, quench, spectral, vqe_step


def collective(chi=1.44):
    """Build the spin operators on all eight sites, independently of pair masks."""
    jplus = np.zeros((256, 256))
    for i in range(8):
        jplus += np.kron(np.kron(np.eye(2**i), [[0., 0.], [1., 0.]]), np.eye(2**(7-i)))
    jminus = jplus.T
    jz = (jplus@jminus - jminus@jplus) / 2
    return jz - chi*(jplus@jplus + jminus@jminus) / 14


class DynamicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = collective()
        cls.even = np.flatnonzero([bin(x).count("1") % 2 == 0 for x in range(256)])
        cls.vacuum = np.eye(256)[0]
        cls.e, cls.u = np.linalg.eigh(cls.h)
        cls.coeff = cls.u.T @ cls.vacuum

    def test_collective_hamiltonian(self):
        np.testing.assert_allclose(hamiltonian(), self.h[np.ix_(self.even, self.even)])
        self.assertAlmostEqual(self.e[0], -4.6778852603737)
        self.assertAlmostEqual(spectral(self.vacuum)["e0"], self.e[0])

    def test_nonsymmetric_input(self):
        # Antisymmetric on the first two spins, hence orthogonal to every J=4 state.
        orthogonal = np.zeros(256)
        orthogonal[[0b01000001, 0b10000001]] = np.array([1, -1])/np.sqrt(2)
        p = spectral(orthogonal)
        self.assertAlmostEqual(p["w0"], 0.)
        self.assertAlmostEqual(p["energy"], orthogonal @ self.h @ orthogonal)
        self.assertAlmostEqual(p["fidelity"], 0.)
        self.assertAlmostEqual(np.linalg.norm(p["state"]), 1.)

    def test_quench(self):
        coarse, fine = quench(8), quench(16)
        ref = self.u @ (self.coeff * np.exp(-1j*self.e))
        n = np.array([bin(i).count("1") for i in range(256)])/8
        self.assertAlmostEqual(fine["exact"], n @ abs(ref)**2)
        self.assertAlmostEqual(fine["trotter"], n @ abs(fine["state"])**2)
        self.assertAlmostEqual(fine["infidelity"], 1-abs(np.vdot(ref, fine["state"]))**2)
        self.assertTrue(3.9 < coarse["error"]/fine["error"] < 4.1)
        self.assertEqual(fine["pair_gates"], 16*55)
        self.assertAlmostEqual(quench(4, chi=0)["trotter"], 0.)
        self.assertAlmostEqual(quench(4, time=0)["infidelity"], 0.)

    def test_one_layer(self):
        r = vqe_step(self.vacuum)
        self.assertAlmostEqual(r["theta"], .11)
        self.assertEqual(r["evaluations"], 161)
        self.assertLess(r["energy"], r["initial"])
        self.assertGreaterEqual(r["energy"], self.e[0] - 1.e-12)
        x = self.vacuum.reshape([2]*8)
        c, s = np.cos(r["theta"]), np.sin(r["theta"])
        gate = np.array([[c,0,0,-s], [0,1,0,0], [0,0,1,0], [s,0,0,c]])
        for i, j in combinations(range(8), 2):
            rotated = gate @ np.moveaxis(x, (i,j), (0,1)).reshape(4,-1)
            x = np.moveaxis(rotated.reshape([2]*8), (0,1), (i,j))
        np.testing.assert_allclose(x.ravel(), r["state"], atol=1.e-12)
        self.assertAlmostEqual(r["energy"], x.ravel() @ self.h @ x.ravel())

    def test_vqe_can_keep_input(self):
        x = 1j*self.vacuum
        r = vqe_step(x, chi=0., angles=[.1, .2])
        self.assertEqual(r["evaluations"], 3)
        self.assertEqual(r["theta"], 0.)
        np.testing.assert_allclose(r["state"], x)

    def test_clock_via_inverse_fourier_transform(self):
        m = 2**9
        phase = -(self.e + 16) / 32
        clock = np.exp(2j*np.pi*phase[:, None]*np.arange(m)) / np.sqrt(m)
        # Inverse QFT for the book's positive-sign Fourier convention.
        power = abs(np.fft.fft(clock, norm="ortho"))**2 * abs(self.coeff[:, None])**2
        energies = -16 + 32*((-np.arange(m)) % m)/m
        nearest = np.argmin(abs(energies - self.e[0]))
        p = spectral(self.vacuum, bits=9, tolerance=.1)
        self.assertAlmostEqual(power.sum(), 1.)
        self.assertAlmostEqual(p["hit"], power[:, abs(energies-self.e[0]) <= .1].sum())
        self.assertAlmostEqual(p["nearest"], power[:, nearest].sum())
        self.assertEqual(p["nearest_energy"], energies[nearest])
        self.assertAlmostEqual(p["clock_fidelity"], power[0, nearest]/p["nearest"])
        self.assertAlmostEqual(p["qpe_time"], 2*np.pi*(m-1)/32)
        self.assertEqual(spectral(self.vacuum, bits=8)["hit"], 0.)

    def test_accepted_branch_and_restarts(self):
        visits, cost = 0., 0.
        state = self.vacuum
        times = [.4, -.5, 1.5, .9]
        p = spectral(state, times=times, detuning=.17)
        for t in times:
            visits += np.linalg.norm(state)**2
            cost += abs(t)*np.linalg.norm(state)**2
            step = (self.u * np.exp(-1j*(self.e-p["target"])*t)) @ self.u.T
            state = .5*(state + step @ state)
        survival = np.linalg.norm(state)**2
        self.assertAlmostEqual(p["survival"], survival)
        self.assertAlmostEqual(p["fidelity"], abs(self.u[:, 0] @ state)**2 / survival)
        self.assertAlmostEqual(p["attempts"], 1/survival)
        self.assertAlmostEqual(p["cycles"], visits/survival)
        self.assertAlmostEqual(p["rodeo_time"], cost/survival)
        np.testing.assert_allclose(p["state"], state / np.sqrt(survival), atol=1.e-12)

    def test_empty_and_impossible_filter(self):
        r = spectral(self.vacuum, times=[])
        self.assertEqual(r["cycles"], 0.)
        self.assertAlmostEqual(r["fidelity"], r["w0"])
        np.testing.assert_allclose(r["state"], self.vacuum, atol=1.e-12)
        r = spectral(self.vacuum, chi=0., detuning=1., times=[np.pi])
        self.assertEqual(r["survival"], 0.)
        self.assertIsNone(r["state"])
        self.assertTrue(np.isinf(r["attempts"]))

    def test_bad_controls(self):
        for controls in ({"chi":3.}, {"bits":0}, {"times":[np.nan]}, {"tolerance":-.01}):
            with self.assertRaises(ValueError):
                spectral(self.vacuum, **controls)
        for psi in (np.eye(256)[1], np.zeros(256), np.eye(5)[0]):
            with self.assertRaises(ValueError):
                vqe_step(psi)
        with self.assertRaises(ValueError):
            quench(0)


if __name__ == "__main__":
    unittest.main()
