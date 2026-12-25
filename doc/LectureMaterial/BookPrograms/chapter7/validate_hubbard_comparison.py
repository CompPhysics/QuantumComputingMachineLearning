"""Independent Hubbard dynamics checks. Run python3 validate_hubbard_comparison.py."""
from itertools import combinations
import unittest

import numpy as np
from numpy.testing import assert_allclose

import hubbard_model as model


# Build a second representation in the complete eight-qubit Fock basis.
# In a creation or annihilation string, count occupied lower-index modes
# before each operation, including across the two spin blocks.
def one_body(create, destroy):
    op = np.zeros((256, 256))
    for initial in range(256):
        bits = [int(c) for c in f"{initial:08b}"]
        if not bits[destroy]:
            continue
        exponent = sum(bits[:destroy])
        bits[destroy] = 0
        if bits[create]:
            continue
        exponent += sum(bits[:create])
        bits[create] = 1
        final = sum(b << (7-i) for i, b in enumerate(bits))
        op[final, initial] = (-1.)**exponent
    return op


PAIRS = tuple(combinations(range(4), 2))
INDEX = [sum(1 << (7-i) for i in up) + sum(1 << (3-j) for j in down)
         for up in PAIRS for down in PAIRS]
N = [np.diag(one_body(i, i)) for i in range(8)]
DOUBLE = sum(N[i] * N[i+4] for i in range(4))
RAISE = sum(one_body(i, i+4) for i in range(4))[:, INDEX]


def hopping(start):
    matrix = sum(one_body(spin+site, spin+(site+1) % 4)
                 for spin in (0, 4) for site in (start, start+2))
    return -(matrix + matrix.T)[np.ix_(INDEX, INDEX)]


EVEN, ODD = hopping(0), hopping(1)
K = EVEN + ODD
D = np.diag(4 * DOUBLE[INDEX])
H = K + D
IDENTITY = np.eye(36)


def evolve(A, t):
    w, v = np.linalg.eigh(A)
    return (v * np.exp(-1j*t*w)) @ v.T


def apply_pair(psi, first, block):
    """Second-quantize a real two-mode orbital map on adjacent modes."""
    gate = np.zeros((4, 4))
    gate[0, 0] = 1.
    gate[3, 3] = np.linalg.det(block)
    gate[np.ix_([2, 1], [2, 1])] = block
    gate = np.kron(np.eye(2**first), np.kron(gate, np.eye(2**(6-first))))
    return gate @ psi


class HubbardChecks(unittest.TestCase):
    def test_fock_signs_and_boundary(self):
        self.assertEqual(tuple(model.BASIS), PAIRS)
        assert_allclose(model.K_EVEN, EVEN)
        assert_allclose(model.K_ODD, ODD)
        assert_allclose(model.H, H)
        assert_allclose(model.NDOUBLE, DOUBLE[INDEX])
        assert_allclose(model.D, D)
        # The two possible spectator sites between 0 and 3 give +1.
        self.assertEqual(ODD[6*0, 6*4], 1.)
        self.assertEqual(ODD[1, 5], 1.)

    def test_band_and_period(self):
        B = D - 4*IDENTITY
        self.assertAlmostEqual(np.linalg.norm(K, 2), 4.)
        self.assertAlmostEqual(np.linalg.norm(B, 2), 4.)
        self.assertAlmostEqual(np.linalg.norm(B @ K + K @ B, 2), 16.)
        self.assertLess(np.linalg.norm(H - 4*IDENTITY, 2), np.sqrt(48))
        self.assertAlmostEqual(np.linalg.eigvalsh(H)[0], -2.10274848346207)

    def test_open_shell_circuit(self):
        # Orbital slots (b,a,d,c) per spin. Both a's are filled.
        psi = np.zeros(256)
        psi[[0b11000101, 0b01011100]] = 1/np.sqrt(2)
        mix = np.array([[1., 1.], [1., -1.]])/np.sqrt(2)
        turn = np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
        swap = np.array([[0., 1.], [1., 0.]])
        for base in (0, 4):
            for pos, block in ((1, mix), (0, turn), (2, mix), (1, swap)):
                psi = apply_pair(psi, base+pos, block)
        # A common minus sign places the occupied a before b.
        assert_allclose(-psi[INDEX], model.REF, atol=1.e-14)
        self.assertAlmostEqual(np.linalg.norm(psi[INDEX]), 1.)
        assert_allclose(K @ model.REF, -4*model.REF, atol=1.e-14)
        self.assertAlmostEqual(model.REF @ H @ model.REF, -1.)
        self.assertEqual(model.REF_CNOT, 3 + 2*4*2)
        self.assertEqual(model.RAMP_SEED_CNOT, model.REF_CNOT)

    def test_invariant_block_and_window(self):
        basis = model.reference_block()
        assert_allclose(basis.T @ basis, np.eye(3), atol=1.e-14)
        assert_allclose(abs(basis.T @ model.REF)**2, [3/8, 1/2, 1/8])
        k3 = np.array([[0., -np.sqrt(12), 0.], [-np.sqrt(12), 0., -2.], [0., -2., 0.]])
        assert_allclose(K @ basis, basis @ k3, atol=1.e-14)
        assert_allclose(D @ basis, basis @ np.diag([0., 4., 8.]))
        h3 = basis.T @ H @ basis
        for n, determinant in enumerate((3., 9., 87.), start=1):
            self.assertAlmostEqual(np.linalg.det((h3+3*np.eye(3))[:n, :n]), determinant)
        self.assertAlmostEqual(np.linalg.eigvalsh(h3)[0], np.linalg.eigvalsh(H)[0])
        self.assertGreater(np.linalg.eigvalsh(h3)[1], -1.)

    def test_correlated_seed(self):
        psi = model.seed()
        self.assertAlmostEqual(np.linalg.norm(psi), 1.)
        e0 = 4 - np.sqrt(32)
        assert_allclose((EVEN + D) @ psi, e0*psi, atol=1.e-14)
        self.assertAlmostEqual(np.linalg.eigvalsh(EVEN + D)[0], e0)
        self.assertAlmostEqual(psi @ H @ psi, e0)
        self.assertEqual(model.SEED_CNOT, 6)

    def test_spin_and_extra_symmetries(self):
        basis = model.reference_block()
        outside = IDENTITY - basis @ basis.T
        for state in (model.REF, model.seed(), model.growth(), model.ramp()):
            assert_allclose(RAISE @ state, 0., atol=1.e-13)
        assert_allclose(outside @ model.ramp(), 0., atol=1.e-13)
        self.assertGreater(np.linalg.norm(outside @ model.growth()), .1)

    def test_product_formula(self):
        assert_allclose(EVEN @ ODD, ODD @ EVEN)
        for dt in (-.2, .11, .04):
            phase = evolve(D, dt/2)
            assert_allclose(model.step(dt), phase @ evolve(K, dt) @ phase, atol=1.e-13)
            assert_allclose(model.step(dt) @ model.step(-dt), IDENTITY, atol=1.e-13)
        errors = [np.linalg.norm(evolve(H, .3) - np.linalg.matrix_power(model.step(.3/n), n))
                  for n in (8, 16, 32)]
        assert_allclose(np.array(errors[:-1])/errors[1:], [4, 4], rtol=.005)
        self.assertEqual(model.RAMP_CNOT, 8*2 + 2*4*2)
        self.assertEqual(model.GROWTH_CNOT, model.RAMP_CNOT)
        self.assertEqual(model.CONTROLLED_CNOT, 8*2*4 + 2*4*4)

    def test_midpoint_paths(self):
        T, n = 1.3, 7
        for grow in (True, False):
            psi = model.seed() if grow else model.REF
            for k in range(n):
                s = (1-np.cos(np.pi*(k+.5)/n))/2
                phase = evolve(D if grow else s*D, T/(2*n))
                psi = phase @ evolve(EVEN + s*ODD if grow else K, T/n) @ phase @ psi
            prepare = model.growth if grow else model.ramp
            assert_allclose(prepare(T, n), psi, atol=5.e-13)
            with self.assertRaises(ValueError):
                prepare(T, 1.5)
            with self.assertRaises(ValueError):
                prepare(0., n)


if __name__ == "__main__":
    unittest.main(verbosity=2)
