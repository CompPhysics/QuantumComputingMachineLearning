"""Independent small-system checks for the Chapter 5 DMRG and QPE example.

Run with python3 BookPrograms/chapter5/validate_mps_qpe.py. The references
use a fixed-charge block of the Chapter 3 MPO and an explicit clock.
"""
from functools import lru_cache
from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / d) for d in ("chapter5", "chapter3", "common")]
from dmrg import solve
from dmrg_models import make_model, matrix
from mps_tools import to_vector
from qpe_models import run_qpe
from mps_preparation import self_test, inverse_probability
from pauli import string_matrix
from mps_qpe import CAPS, trial, analyse, runs_needed, cost, heisenberg_step


# Bit strings are in Chapter 5 order. Half the Hubbard bits give the up spins.
REFERENCE = {"lipkin": "0000", "pairing": "1100",
             "heisenberg": "0101", "hubbard": "10100101"}
LAMBDA = {"lipkin": 6., "pairing": 8.5, "heisenberg": 3., "hubbard": 20.}
get_trial = lru_cache(None)(trial)


def spin_major():
    """Full permutation from site order, counting each occupied crossing."""
    F = np.zeros((256, 256))
    for old in range(256):
        bits = format(old, "08b")
        up, down = bits[::2], bits[1::2]
        crosses = sum(up[i+1:].count("1") for i in range(4) if down[i] == "1")
        F[int(up+down, 2), old] = (-1)**crosses
    return F


@lru_cache(None)
def reference(name):
    """Hamiltonian and sector eigenvectors embedded in the full register."""
    H = matrix(make_model(name).mpo)
    if name == "hubbard":
        F = spin_major()
        H = F @ H @ F.T
        sector = [i for i in range(256)
                  if bin(i >> 4).count("1") == bin(i & 15).count("1") == 2]
    elif name == "lipkin":
        sector = [i for i in range(16) if bin(i).count("1") % 2 == 0]
    else:
        sector = [i for i in range(16) if bin(i).count("1") == 2]
    energies, V = np.linalg.eigh(H[np.ix_(sector, sector)])
    Q = np.zeros((len(H), len(sector)), dtype=V.dtype)
    Q[sector] = V
    assert_allclose(H @ Q, Q * energies, atol=1e-12)
    return H, energies, Q


def clock(state, m, origin_shift=0.):
    """Build all inverse-QFT amplitudes and keep the system register."""
    H, energies, Q = reference(state.name)
    offset = np.trace(H).real / len(H) + origin_shift
    t = .9*np.pi/LAMBDA[state.name]
    phases = np.exp(-1j*t*np.outer(np.arange(2**m), energies-offset))
    amps = np.fft.fft(phases, axis=0) / 2**m
    psi = (amps * (Q.conj().T @ state.psi)) @ Q.T
    grid = offset - 2*np.pi*np.fft.fftfreq(2**m)/t
    ground = Q[:, abs(energies-energies[0]) < 1.e-11]
    return grid, psi, ground


class Inputs(unittest.TestCase):
    def test_reversed_preparation(self):
        from mps_qpe import spectrum
        tr = trial("hubbard", 8)
        _, vectors = spectrum("hubbard")
        for x in (tr.psi, vectors[:, 0], (vectors[:, 0]+1j*vectors[:, 1])/np.sqrt(2)):
            assert_allclose(inverse_probability(tr.circuit, x),
                            abs(np.vdot(tr.psi, x))**2, atol=1.e-12)
        for x in (np.array([]), np.zeros(256), np.ones(3)/np.sqrt(3)):
            with self.assertRaises(ValueError):
                inverse_probability(tr.circuit, x)

    def test_preparation_synthesis(self):
        self_test()

    def test_direct_references(self):
        for name, bits in REFERENCE.items():
            with self.subTest(model=name):
                tr = get_trial(name, None)
                self.assertEqual(tr.cnots, 0)
                self.assertEqual(tr.work, 0)
                self.assertAlmostEqual(abs(tr.psi[int(bits, 2)])**2, 1.)
                assert_allclose(tr.H.matrix(), reference(name)[0], atol=1.e-12)

    def test_prepared_mps_in_the_correct_sector_and_basis(self):
        self.assertEqual(set(CAPS), set(REFERENCE))
        for name, caps in CAPS.items():
            H, energies, Q = reference(name)
            for chi in caps:
                with self.subTest(model=name, chi=chi):
                    tr = get_trial(name, chi)
                    self.assertLess(tr.leakage, 1.e-16)
                    self.assertLessEqual(tr.bond, chi)
                    self.assertEqual(tr.work, int(tr.bond-1).bit_length())
                    self.assertAlmostEqual(np.linalg.norm(Q.conj().T @ tr.psi), 1.)
                    self.assertAlmostEqual(tr.E0, energies[0])
                    self.assertAlmostEqual(tr.gap, energies[1]-energies[0])
                    self.assertLessEqual(1-tr.overlap, (tr.energy-tr.E0)/tr.gap + 1e-11)
                    self.assertAlmostEqual(tr.energy, np.vdot(tr.psi, H @ tr.psi).real)
                    self.assertAlmostEqual(tr.overlap, abs(np.vdot(Q[:, 0], tr.psi))**2)
                    if chi == max(caps):
                        self.assertAlmostEqual(tr.overlap, 1.)

    def test_preparation_costs(self):
        for name in REFERENCE:
            self.assertEqual(get_trial(name, 1).cnots, 0)
        # Four qubit sites of rank profile 1,2,2,2,1. Each input column
        # needs two real multiplexors, each with two CNOTs.
        self.assertEqual(get_trial("heisenberg", 2).cnots, (1+2+2+2)*4)
        # A complete Hubbard MPS has ranks 1,4,16,4,1. At the two inner
        # steps there are six active wires, at the ends four. Six adjacent
        # exchanges each add four CNOTs to the preparation in site order.
        count = (1+4)*4*8 + (4+16)*6*32 + 6*4
        self.assertEqual(get_trial("hubbard", 16).cnots, count)

    def test_hubbard_signs_change_the_physics(self):
        tr = get_trial("hubbard", 16)
        site_state = to_vector(solve(make_model("hubbard"), 16).cores)
        F = spin_major()
        self.assertAlmostEqual(abs(np.vdot(tr.psi, F @ site_state))**2, 1.)
        wrong = abs(np.vdot(reference("hubbard")[2][:, 0], abs(F) @ site_state))**2
        self.assertLess(wrong, .1)
        self.assertAlmostEqual(tr.overlap, 1.)


class Clock(unittest.TestCase):
    def check_window(self, tr, m, tolerance=None, origin_shift=0.):
        row = analyse(tr, m=m, tolerance=tolerance, origin_shift=origin_shift)
        grid, psi, ground = clock(tr, m, origin_shift)
        k = int(abs(grid-tr.E0).argmin())
        keep = ([k] if tolerance is None else np.flatnonzero(abs(grid-tr.E0) <= tolerance))
        prob = np.linalg.norm(psi[keep])**2
        joint = np.linalg.norm(psi[keep] @ ground.conj())**2
        self.assertEqual(row["bin"], k)
        self.assertEqual(row["bins"], len(keep))
        self.assertEqual(row["mode"], int((abs(psi)**2).sum(axis=1).argmax()))
        self.assertAlmostEqual(row["bin_energy"], grid[k])
        self.assertAlmostEqual(row["spacing"], abs(grid[1]-grid[0]))
        self.assertAlmostEqual(row["probability"], prob)
        self.assertAlmostEqual(row["joint"], joint)
        self.assertAlmostEqual(row["overlap"], tr.overlap)
        self.assertEqual(row["prep_cnot"], tr.cnots)
        self.assertEqual(row["calls"], 2**m-1)
        if prob:
            self.assertAlmostEqual(row["fidelity"], joint/prob)
            self.assertAlmostEqual(row["mean_runs"], 1/prob)
            self.assertEqual(row["runs95"], runs_needed(prob))
            self.assertAlmostEqual(cost(row, 100), (tr.cnots+100)/prob, places=6)
        else:
            self.assertTrue(np.isnan(row["fidelity"]))
            for value in (row["mean_runs"], row["runs95"], cost(row, 100)):
                self.assertEqual(value, np.inf)
        return row

    def test_eight_bit_clock(self):
        for name, caps in CAPS.items():
            for chi in (None, *caps):
                with self.subTest(model=name, chi=chi):
                    self.check_window(get_trial(name, chi), 8)

    def test_reference_table(self):
        # The reported overlaps are squared magnitudes, with four-digit rounding.
        entries = {"lipkin": (0.9358, 0.8973), "pairing": (0.8676, 0.8044),
                   "hubbard": (0.2410, 0.2368), "heisenberg": (0.3333, 0.2917)}
        for name, (w, p) in entries.items():
            row = analyse(get_trial(name, None), m=8)
            self.assertAlmostEqual(row["overlap"], w, places=4)
            self.assertAlmostEqual(row["probability"], p, places=4)

    def test_empty_and_multibin_windows(self):
        tr = get_trial("hubbard", 4)
        # The 4-bit grid misses the target by about 0.55 energy units.
        self.check_window(tr, 4, tolerance=.1)
        self.check_window(tr, 8, tolerance=.25)

    def test_hubbard_conditional_state_from_controlled_powers(self):
        for chi in (None, 4):
            tr = get_trial("hubbard", chi)
            direct = self.check_window(tr, 4)
            qpe = run_qpe(tr.H, tr.psi, 4, method="circuit")
            k = direct["bin"]
            self.assertEqual(k, 2)
            self.assertAlmostEqual(qpe.distribution()[k], direct["probability"])
            ground = reference("hubbard")[2][:, 0]
            self.assertAlmostEqual(abs(np.vdot(ground, qpe.collapse(k)))**2,
                                   direct["fidelity"])

    def test_coarse_bin_can_contain_mostly_excited_states(self):
        tr = get_trial("hubbard", None)
        coarse, fine = (analyse(tr, m=m) for m in (4, 8))
        self.assertGreater(coarse["probability"], fine["probability"])
        self.assertLess(coarse["fidelity"], .4)
        self.assertGreater(fine["fidelity"], .94)

    def test_all_bins_recover_the_input_weight(self):
        tr = get_trial("pairing", 2)
        row = self.check_window(tr, 5, tolerance=100.)
        self.assertAlmostEqual(row["probability"], 1.)
        self.assertAlmostEqual(row["fidelity"], tr.overlap)

    def test_trotterized_heisenberg_clock(self):
        # Apply U^j successively, forming each Pauli exponential analytically.
        tr = get_trial("heisenberg", 2)
        m = 8
        I = np.eye(16)
        for r in (1, 4):
            step = I
            for word, value in tr.H.terms.items():
                angle = value*.9*np.pi/(3*r)
                step = (np.cos(angle)*I - 1j*np.sin(angle)*string_matrix(word)) @ step
            U = np.linalg.matrix_power(step, r)
            times = np.empty((2**m, 16), complex)
            times[0] = tr.psi
            for j in range(1, len(times)):
                times[j] = U @ times[j-1]
            psi = np.fft.fft(times, axis=0)/len(times)
            p = np.sum(abs(psi)**2, axis=1)
            k = 77
            ground = reference("heisenberg")[2][:, 0]
            f = abs(np.vdot(ground, psi[k]))**2 / p[k]
            row = heisenberg_step(tr, r, m=m)
            self.assertEqual((row["bin"], row["mode"]), (k, p.argmax()))
            self.assertAlmostEqual(row["probability"], p[k])
            self.assertAlmostEqual(row["fidelity"], f)
            # Twelve controlled two-body words per step and an 8-qubit inverse QFT.
            self.assertEqual(row["clock_cnot"], 255*r*12*4 + 28*2 + 4*3)
            self.assertAlmostEqual(row["expected_cnot"], cost(row, row["clock_cnot"]))

    def test_shifted_origin(self):
        tr = get_trial("hubbard", 16)
        a = analyse(tr)
        shift = a["spacing"]/2
        b = self.check_window(tr, 8, origin_shift=shift)
        self.assertLess(b["probability"], a["probability"])
        self.assertAlmostEqual(b["fidelity"], 1.)
        self.assertEqual(a["overlap"], b["overlap"])
        c = self.check_window(tr, 8, tolerance=.05, origin_shift=shift)
        self.assertEqual(c["bins"], 0)
        for invalid in (np.inf, np.nan, 100, 1j):
            with self.assertRaises(ValueError):
                analyse(tr, origin_shift=invalid)

    def test_invalid_clock_arguments(self):
        tr = get_trial("pairing", 2)
        for m in (0, True, 2.5):
            with self.assertRaises(ValueError):
                analyse(tr, m=m)
        for tol in (-.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                analyse(tr, tolerance=tol)
        with self.assertRaises(ValueError):
            heisenberg_step(tr, 1)

    def test_exact_input_inexact_phase(self):
        tr = get_trial("lipkin", max(CAPS["lipkin"]))
        p8, p10 = (analyse(tr, m=m) for m in (8, 10))
        self.assertAlmostEqual(p10["fidelity"], 1.)
        self.assertGreater(p8["probability"], .95)
        self.assertLess(p10["probability"], .5)
        self.assertEqual((p8["bin"], p10["bin"]), (81, 324))
        self.assertAlmostEqual(p8["bin_energy"], p10["bin_energy"])


class Repetitions(unittest.TestCase):
    def test_smallest_sufficient_integer(self):
        for p in (.1, .503, .95, .9999):
            r = runs_needed(p)
            self.assertLessEqual((1-p)**r, .05+1.e-14)
            self.assertGreater((1-p)**(r-1), .05-1.e-14)
        self.assertEqual(runs_needed(.95), 1)
        self.assertEqual(runs_needed(.94999), 2)
        self.assertEqual(runs_needed(1.), 1)
        self.assertEqual(runs_needed(0.), np.inf)
        self.assertEqual(runs_needed(.5, failure=.01), 7)

    def test_invalid_repetition_arguments(self):
        for p, failure in ((-.1, .05), (1.1, .05), (.2, 1.), (.2, 0.)):
            with self.assertRaises(ValueError):
                runs_needed(p, failure=failure)
        with self.assertRaises(ValueError):
            cost(analyse(get_trial("pairing", 2)), -1)

    def test_small_probabilities(self):
        self.assertEqual(runs_needed(1.e-12), int(np.ceil(np.log(.05)/np.log1p(-1.e-12))))


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (Inputs, Clock, Repetitions))
    if not unittest.TextTestRunner(verbosity=0, stream=sys.stdout).run(suite).wasSuccessful():
        raise AssertionError("MPS and QPE checks failed")
