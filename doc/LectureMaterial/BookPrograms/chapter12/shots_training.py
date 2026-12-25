"""Chapter 12, Sec. 12.5: training a quantum autoencoder from a finite number of measurements.

Each circuit evaluation draws S states from the training ensemble, runs the encoder once
on each and counts how often every trash qubit reads zero: a binomial variable with success
probability 1 - C.  Gradients come from the parameter-shift rule, the optimizer is Adam.
The cost quoted in Table 12-shots is the exact cost at the final angles.  35 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from lipkin_family import LipkinFamily, ensemble, spectrum, tail
from optimize import Adam
from quantum_autoencoder import QuantumAutoencoder, RealCircuit, factors


def measured_cost(qae, theta, A, shots, rng):
    """Fraction of runs in which the trash register does not read all zeros."""
    C = qae.cost(theta, A)
    return C if shots is None else rng.binomial(shots, min(max(C, 0.0), 1.0)) / shots


def train(qae, A, shots, steps=200, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-np.pi, np.pi, qae.circuit.n_params)
    opt, history = Adam(lr=lr), []
    E = np.pi / 2 * np.eye(len(theta))
    for step in range(steps):
        history.append(qae.cost(theta, A))
        g = np.array([(measured_cost(qae, theta + e, A, shots, rng)
                       - measured_cost(qae, theta - e, A, shots, rng)) / 2 for e in E])
        opt.lr = lr * (1 - step / steps)                 # decreasing step averages the noise
        theta = opt.step(theta, g)
    history.append(qae.cost(theta, A))
    return theta, np.array(history)


if __name__ == "__main__":
    fam = LipkinFamily()
    X = fam.states[fam.index("train")]
    lam, _ = spectrum(ensemble(X))
    A = fam.compact() @ factors(X)
    qae = QuantumAutoencoder(RealCircuit(3, 4), 1)
    steps, eps = 200, tail(lam, 2)
    print(f"Table 12-shots: three qubits, one latent; {qae.circuit.n_params} angles, {steps} Adam steps, eight starts")
    print("shots per circuit   states consumed    median C    largest C    median excess over eps_2")
    curves = {}
    for S in (100, 1000, 10000, None):
        runs = [train(qae, A, S, steps, seed=s)[1] for s in range(8)]
        final = np.array([h[-1] for h in runs])
        curves[S] = np.median(runs, axis=0)
        used = "exact" if S is None else f"{2 * qae.circuit.n_params * steps * S:.1e}"
        print(f"{'exact' if S is None else S:>12}   {used:>15}       {np.median(final):.2e}     {final.max():.2e}     {np.median(final) - eps:.1e}")
    print(f"bound eps_2 = {eps:.2e}; runs that resolve it to 10 per cent: {(1 - eps) / (eps * 0.01):.1e}")
