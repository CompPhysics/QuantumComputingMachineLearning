"""Independent checks for Chapter 13. Run python3 validate_pulse.py."""
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pulse_control as pc


def enumerate_control(angles, fixed=None, flip=.15):
    """Propagate both physical signs through actual two-component states.

    Marginalize the commanded sign at each node. No count-based reward table,
    Bellman recursion or policy probability helper is used here.
    """
    c, s = np.cos(np.pi/8), np.sin(np.pi/8)
    gate = np.array([[c, -s], [s, c]])
    answer = 0.
    for realized in product((-1, 1), repeat=6):
        state = np.array([1., 0.])
        chance = 1.
        for t, sign in enumerate(realized):
            x = 2*state[0]*state[1]
            f = 0 if abs(x) < 1e-12 else np.sign(x)
            command = (1+np.sin(f*angles[t]))/2 if fixed is None else float(fixed[t] == 1)
            same = command if sign == 1 else 1-command
            chance *= same*(1-flip)+(1-same)*flip
            state = (gate if sign == 1 else gate.T) @ state
        answer += chance*state[1]**2
    return answer


class PulseTests(unittest.TestCase):
    def test_count_and_state(self):
        u = pc.ry(np.pi/4)
        np.testing.assert_allclose(np.linalg.matrix_power(u, 8), -np.eye(2), atol=1e-14)
        for n in range(-6, 7):
            self.assertAlmostEqual(np.linalg.matrix_power(u, n)[1, 0]**2, pc.TARGET[n%8])

    def test_open_loop(self):
        words, values = pc.open_loop()
        np.testing.assert_allclose(values, [enumerate_control(None, w) for w in words])
        self.assertAlmostEqual(values.max(), .6791343125)

    def test_feedback(self):
        for theta in [np.zeros(6), np.linspace(-.5, 1., 6), np.full(6, np.pi/2)]:
            self.assertAlmostEqual(pc.expected(theta), enumerate_control(theta))
        self.assertAlmostEqual(pc.bellman(), .87836875)
        self.assertAlmostEqual(pc.bellman(), pc.expected(np.full(6, np.pi/2)))

    def test_actuator_limits(self):
        self.assertAlmostEqual(pc.bellman(flip=0), 1.)
        self.assertAlmostEqual(pc.bellman(flip=.5), .4375)
        self.assertAlmostEqual(pc.open_loop(flip=.5)[1].min(), pc.bellman(flip=.5))

    def test_circuit_and_surrogate(self):
        for angle in np.linspace(-np.pi, np.pi, 17):
            p = [pc.ry(np.pi/2+f*angle)[1, 0]**2 for f in pc.FEATURE]
            np.testing.assert_allclose(pc.policy(angle), p, atol=1e-14)
            np.testing.assert_allclose(pc.policy(angle, circuit=False), p, atol=1e-14)

    def test_shift_each_occurrence(self):
        theta, eps = .4, 1.e-5
        derivative = (enumerate_control([theta+eps]*6)-enumerate_control([theta-eps]*6))/(2*eps)
        total, joint = pc.gradients(theta)
        self.assertAlmostEqual(total, derivative, places=8)
        self.assertGreater(abs(joint-derivative), .05)

    def test_sampled_episodes(self):
        scores = pc.rollout(np.full((30_000, 6), np.pi/2), np.random.default_rng(7))
        self.assertTrue(np.isin(scores, [0., 1.]).all())
        self.assertLess(abs(scores.mean()-pc.bellman()), .015)

    def test_training_replay(self):
        rng = np.random.default_rng
        a = pc.train_policy(rng(6), runs=9, batches=8)
        b = pc.train_policy(rng(6), runs=9, batches=8, circuit=False)
        np.testing.assert_array_equal(a, b)
        self.assertTrue((abs(a) <= np.pi/2).all())
        q = pc.train_q(rng(2), runs=9, batches=4)
        self.assertTrue(np.isin(q, [0., .5, 1.]).all())
        self.assertTrue(np.all(pc.bellman(q) <= pc.bellman()+1e-12))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PulseTests)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise AssertionError("Pulse-control tests failed")
