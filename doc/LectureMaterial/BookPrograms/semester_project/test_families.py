"""Checks independent of the Chapter 3 MPO channels and DMRG sweeps."""
import unittest
import numpy as np

import families as f


def explicit_sector(name, coupling):
    """Enumerate physical strings, then apply the local rules one column at a time."""
    strings = [format(i, "08b") for i in range(256)]
    if name == "hubbard":
        basis = [s for s in strings if s[::2].count("1") == s[1::2].count("1") == 2]
    else:
        basis = [s for s in strings if s.count("1") == 4]
    h = np.zeros((len(basis), len(basis)))
    ring = [(i, (i+1) % 8) for i in range(8)]
    if name == "pairing":
        edges = [(i, j) for i in range(8) for j in range(i+1, 8)]
    elif name == "heisenberg":
        edges = ring
    else:
        edges = [(i, (i+2) % 8) for i in range(8)]
    for j, s in enumerate(basis):
        if name == "pairing":
            h[j, j] = 2*sum(i for i in range(8) if s[i] == "1") - 4*coupling/2
        elif name == "heisenberg":
            h[j, j] = coupling * sum(1 if s[a] == s[b] else -1 for a, b in ring) / 4
        else:
            h[j, j] = coupling * sum(s[i:i+2] == "11" for i in range(0, 8, 2))
        for a, b in edges:
            if s[a] == s[b]:
                continue
            t = list(s)
            t[a], t[b] = t[b], t[a]
            i = basis.index("".join(t))
            if name == "hubbard":
                # The longer path in the site-major ordering matters at the seam.
                lo, hi = sorted((a, b))
                h[i, j] = -(-1)**s[lo+1:hi].count("1")
            else:
                h[i, j] = -coupling/2 if name == "pairing" else .5
    return np.array([int(s, 2) for s in basis]), h


class FamilyTests(unittest.TestCase):
    def test_split_and_anchors(self):
        groups = f.labels()
        order = ("train", "validation", "interpolation", "gap", "extrapolation")
        self.assertEqual([sum(groups == g) for g in order], [26, 13, 13, 9, 20])
        np.testing.assert_array_equal(np.flatnonzero(groups == "gap"), np.arange(32, 41))
        np.testing.assert_array_equal(np.flatnonzero(groups == "extrapolation"), np.arange(61, 81))
        self.assertEqual(groups[24], "train")
        for name in f.NAMES:
            scale = 4 if name == "hubbard" else 1
            x = f.grid(name)
            np.testing.assert_allclose(x, np.linspace(.1, 3.1, 81) * scale)
            self.assertEqual(x[24], scale)

    def test_warmups(self):
        self.assertAlmostEqual(f.warmup("pairing"), 0.635548473575598)
        self.assertAlmostEqual(f.warmup("heisenberg"), -2.)
        self.assertAlmostEqual(f.warmup("hubbard"), (4 - np.sqrt(4**2 + 16))/2)

    def test_matrix_elements_and_conservation(self):
        for name in f.NAMES:
            for coupling in f.grid(name)[[0, 24, -1]]:
                with self.subTest(name=name, value=coupling):
                    idx, reference = explicit_sector(name, coupling)
                    np.testing.assert_array_equal(f.sector(name), idx)
                    h = f.matrix(f.model(name, coupling).mpo)
                    # Compare all physical outputs, including the zero rows outside the sector.
                    expected = np.zeros((256, len(idx)))
                    expected[idx] = reference
                    np.testing.assert_allclose(h[:, idx], expected, rtol=0, atol=1e-13)

    def test_anchor_ground_states(self):
        expected = {"pairing": 8.889170412332156, "heisenberg": -3.6510934089371743,
                    "hubbard": -2.1027484834620758}
        for name, energy in expected.items():
            h = f.matrix(f.model(name, f.grid(name)[24]).mpo)
            idx = f.sector(name)
            self.assertAlmostEqual(np.linalg.eigvalsh(h[np.ix_(idx, idx)])[0], energy, places=11)

    def test_observables(self):
        for name in f.NAMES:
            scores = f.diagonal(name)
            self.assertEqual(scores.shape, (256,))
            self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
        p = f.diagonal("pairing")
        self.assertEqual(p[0b11110000], 0.)
        self.assertEqual(p[0b11100001], .25)
        self.assertEqual(p[0b00001111], 1.)
        a = f.diagonal("heisenberg")
        self.assertEqual(a[0b01010101], 1.)
        self.assertEqual(a[0b11110000], .25)
        d = f.diagonal("hubbard")
        self.assertEqual(d[0b10011001], 0.)
        self.assertEqual(d[0b11001001], .5)
        self.assertEqual(d[0b11001100], 1.)

    def test_energy_response(self):
        # Antiparallel fraction a gives dE/dDelta = 8*(1-2a)/4.
        # The normalized doublon count d gives dE/dU = 2*d.
        for name, x in (("heisenberg", 1.), ("hubbard", 4.)):
            ids = f.sector(name)
            def eig(coupling):
                h = f.matrix(f.model(name, coupling).mpo)
                return np.linalg.eigh(h[np.ix_(ids, ids)])
            step = 1.e-4
            vec = eig(x)[1][:, 0]
            y = vec**2 @ f.diagonal(name)[ids]
            expected = 2-4*y if name == "heisenberg" else 2*y
            slope = (eig(x+step)[0][0]-eig(x-step)[0][0]) / (2*step)
            self.assertAlmostEqual(slope, expected, places=7)

    def test_unsupported_inputs(self):
        for fun in (f.grid, f.sector, f.diagonal, f.warmup):
            with self.assertRaises(ValueError):
                fun("other")
        with self.assertRaises(ValueError):
            f.model("heisenberg", np.nan)


if __name__ == "__main__":
    unittest.main()
