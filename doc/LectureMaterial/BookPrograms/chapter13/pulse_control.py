"""FYS5419, Chapter 13. Six imperfect pulses and a measured feedback policy.

Run python3 pulse_control.py. Only the terminal measurement is a reward.
The actuator reports which pulse was applied. Training never sees exact
fidelities, the transition matrix, or the results of a planning calculation.
"""
from itertools import product
from pathlib import Path
import sys
import numpy as np

HORIZON = 6
FLIP = .15
ANGLE = np.pi / 4
J = np.arange(8)
FEATURE = np.array([0, 1, 1, 1, 0, -1, -1, -1])
SEED, RUNS, BATCHES, PAIRS, TEST = 5419, 100, 64, 32, 512
RATE = .20


def ry(angle):
    """Real two-by-two y rotation, in the order |0>, |1>."""
    c, s = np.cos(angle/2), np.sin(angle/2)
    return np.array([[c, -s], [s, c]])


# All rotations act about the same axis. The signed count modulo eight
# specifies the target state up to a global phase, with no interim readout.
TARGET = np.array([(ry(j*ANGLE) @ np.array([1., 0.]))[1]**2 for j in J])


def policy(theta, j=J, circuit=True):
    """Probability of command +1, broadcasting angles against pulse counts."""
    x = np.asarray(theta) * FEATURE[j]
    if circuit:
        # One fresh policy qubit in |0>, then Ry(pi/2 + x) and Z readout.
        return np.sin((np.pi/2 + x)/2)**2
    return (1 + np.sin(x))/2


def outcomes(next_value, flip=FLIP):
    """Action values for commands -1, +1 on the last axis."""
    left = np.roll(next_value, 1, axis=-1)
    right = np.roll(next_value, -1, axis=-1)
    return np.stack(((1-flip)*left + flip*right,
                     (1-flip)*right + flip*left), axis=-1)


def bellman(prob=None, flip=FLIP):
    """Exact value at reset. None maximizes, otherwise use P(+|time,count).

    Supply an array of shape (..., HORIZON, 8) to evaluate several policies.
    Terminal values fold in the expectation of the final Bernoulli reward.
    """
    value = TARGET
    for t in reversed(range(HORIZON)):
        q = outcomes(value, flip)
        if prob is None:
            value = q.max(axis=-1)
        else:
            p = prob[..., t, :]
            value = (1-p)*q[..., 0] + p*q[..., 1]
    return value[..., 0]


def expected(angles, flip=FLIP):
    """Expected reward for one angle per time, optionally batched."""
    angles = np.asarray(angles, float)
    if not angles.ndim or angles.shape[-1] != HORIZON:
        raise ValueError("Provide one policy angle per pulse.")
    return bellman(policy(angles[..., None]), flip)


def open_loop(flip=FLIP):
    """Evaluate every fixed string. No command can use the sign record."""
    strings = np.array(list(product((-1, 1), repeat=HORIZON)))
    prob = np.broadcast_to((strings[..., None] + 1)/2, (len(strings), HORIZON, 8))
    scores = bellman(prob, flip)
    return strings, scores


def gradients(theta):
    """True product-rule shift and the generally incorrect all-at-once shift."""
    angles = np.full(HORIZON, theta)
    delta = np.eye(HORIZON)*np.pi/2
    components = (expected(angles+delta) - expected(angles-delta))/2
    joint = (expected(angles+np.pi/2) - expected(angles-np.pi/2))/2
    return components.sum(), joint


def advance(j, positive, rng, flip=FLIP):
    """Apply the noisy command and update the count from the actuator log."""
    applied = np.logical_xor(positive, rng.random(j.shape) < flip)
    return (j + np.where(applied, 1, -1)) % 8


def rollout(angles, rng, circuit=True, flip=FLIP):
    """Sample one episode per angle schedule, returning terminal bits."""
    j = np.zeros(angles.shape[:-1], dtype=int)
    for t in range(HORIZON):
        command = rng.random(j.shape) < policy(angles[..., t], j, circuit)
        j = advance(j, command, rng, flip)
    return (rng.random(j.shape) < TARGET[j]).astype(float)


def train_policy(rng, runs=RUNS, batches=BATCHES, pairs=PAIRS, circuit=True):
    """Sample a random occurrence of theta per pair, with independent returns."""
    theta = np.zeros(runs)
    history = [theta.copy()]
    for _ in range(batches):
        times = rng.integers(HORIZON, size=(runs, pairs))
        shifts = (np.arange(HORIZON) == times[..., None]) * (np.pi/2)
        base = theta[:, None, None]
        plus = rollout(base+shifts, rng, circuit)
        minus = rollout(base-shifts, rng, circuit)
        estimate = HORIZON/2 * np.mean(plus-minus, axis=1)
        theta = np.clip(theta + RATE*estimate, -np.pi/2, np.pi/2)
        history.append(theta.copy())
    return np.stack(history)


def greedy_plus(q):
    """Greedy policy with a fair coin for ties."""
    gap = q[..., 1] - q[..., 0]
    return (np.sign(gap)+1)/2


def train_q(rng, runs=RUNS, batches=BATCHES, pairs=PAIRS):
    """Online tabular Q-learning. A row is one independent training run."""
    q = np.zeros((runs, HORIZON, 8, 2))
    visits = np.zeros_like(q, dtype=int)
    row = np.arange(runs)
    history = [greedy_plus(q)]
    for _ in range(batches):
        for _ in range(2*pairs):
            j = np.zeros(runs, int)
            for t in range(HORIZON):
                prob = .1 + .8*greedy_plus(q[row, t, j])
                a = (rng.random(runs) < prob).astype(int)
                new = advance(j, a, rng)
                if t+1 == HORIZON:
                    target = (rng.random(runs) < TARGET[new]).astype(float)
                else:
                    target = q[row, t+1, new].max(axis=1)
                index = row, t, j, a
                visits[index] += 1
                q[index] += visits[index]**(-.6)*(target-q[index])
                j = new
        history.append(greedy_plus(q))
    return np.stack(history)


def test_table(prob, rng, copies=TEST):
    """Mean return on fresh episodes of each fixed tabular policy."""
    runs = prob.shape[0]
    j = np.zeros((runs, copies), int)
    for t in range(HORIZON):
        p = prob[np.arange(runs)[:, None], t, j]
        j = advance(j, rng.random(j.shape) < p, rng)
    return (rng.random(j.shape) < TARGET[j]).mean(axis=1)


def experiment(seed=SEED):
    """Evaluate training checkpoints off-line, with fresh final tests."""
    a, b, c, d = np.random.SeedSequence(seed).spawn(4)
    table = train_q(np.random.default_rng(a))
    theta = train_policy(np.random.default_rng(b))
    mirror = train_policy(np.random.default_rng(b), circuit=False)
    # The two samplers use common random numbers to check the circuit identity.
    np.testing.assert_array_equal(mirror, theta)
    probs = np.broadcast_to(theta[..., None], theta.shape+(HORIZON,))
    test_angles = np.broadcast_to(theta[-1, :, None, None], (RUNS, TEST, HORIZON))
    measured = rollout(test_angles, np.random.default_rng(d))
    classical = rollout(test_angles, np.random.default_rng(d), circuit=False)
    np.testing.assert_array_equal(measured, classical)
    return {"Q-learning": (bellman(table), test_table(table[-1], np.random.default_rng(c))),
            "One-angle policy": (expected(probs), measured.mean(axis=1))}


def plot(results):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
    from bookplot import plt, savefig
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7))
    theta = np.linspace(-np.pi/2, np.pi/2, 161)
    true, joint = np.array([gradients(t) for t in theta]).T
    ax = axes[0]
    ax.axhline(0., color="#c1c9d0", lw=1)
    ax.plot(theta, true, color="#163d64", lw=2, label="Sum over occurrences")
    ax.plot(theta, joint, color="#ae4a12", ls="--", lw=1.9, label="Shift all at once")
    ax.set_xticks([-np.pi/2, 0, np.pi/2])
    ax.set_xticklabels([r"$-\pi/2$", "0", r"$\pi/2$"])
    ax.set(xlabel=r"Shared angle $\theta$", ylabel="Return derivative")
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    for (label, (curve, _)), color in zip(results.items(), ["#163d64", "#00766f"]):
        x = np.arange(len(curve))*2*PAIRS
        avg = curve.mean(axis=1)
        se = curve.std(axis=1, ddof=1)/np.sqrt(curve.shape[1])
        ax.plot(x, avg, lw=2, color=color, label=label)
        ax.fill_between(x, avg-1.96*se, avg+1.96*se, color=color, alpha=.16)
    ax.axhline(bellman(), color="0.3", lw=1, ls=":", label="Feedback optimum")
    ax.axhline(open_loop()[1].max(), color="#ae4a12", lw=1.3, ls="--", label="Best fixed string")
    ax.set(xlabel="Training episodes", ylabel="Expected return", xlim=(0, x[-1]), ylim=(.38,.91))
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, 13, "pulse_control")


def main():
    strings, values = open_loop()
    print("Best fixed strings:", strings[np.isclose(values, values.max())].tolist())
    print("Open loop %.9f   optimal feedback %.9f" % (values.max(), bellman()))
    print("Uniform %.9f   angle pi/2 %.9f" %
          (expected(np.zeros(HORIZON)), expected(np.full(HORIZON, np.pi/2))))
    print("At theta=0.4: sum of shifts %.9f   joint shift %.9f" % gradients(.4))
    print(f"Seed {SEED}; {RUNS} runs, {2*PAIRS*BATCHES} training episodes and {TEST} tests each")
    results = experiment()
    print("Learner              exact mean     test mean     SE of test mean")
    for label, (curve, scores) in results.items():
        print(f"{label:19s}  {curve[-1].mean():.7f}      {scores.mean():.7f}"
              f"      {scores.std(ddof=1)/np.sqrt(len(scores)):.7f}")
    print("Classical sine policy matched every training angle and test bit under paired draws.")
    print("Policy measurements per run:", HORIZON*(2*PAIRS*BATCHES + TEST))
    plot(results)


if __name__ == "__main__":
    main()
