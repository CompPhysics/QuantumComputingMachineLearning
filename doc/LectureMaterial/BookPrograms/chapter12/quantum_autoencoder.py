"""Chapter 12, Secs. 12.4-12.6: the quantum autoencoder

An encoder circuit U(theta) acts on n = n_A + n_B qubits.  Qubits 0..n_A-1 are
the latent register A, the last n_B are the trash register B.  The trash cost

    C(theta) = 1 - Tr[(I_A x |0><0|_B) U rho U^dagger],            Eq. (12-trash),

equals the loss of a tied linear autoencoder with the isometry
W = U^dagger (I_A x |0>_B), Eq. (12-theorem), and is bounded from below by the
discarded weight eps_K, K = 2^{n_A}, Eq. (12-bound).

    RealCircuit(n_qubits, n_layers)      layers of R_y on every qubit and a CNOT ladder,
                                         closed by a last layer of R_y; P = n(L+1)
        .run(theta, psi)                 U psi for the columns of psi
        .run_inverse(theta, phi)         U^dagger phi
    QuantumAutoencoder(circuit, n_latent)
        .cost(theta, A, kind)            trash cost, kind "global" or "local"; the columns of A
                                         satisfy A A^T = rho (sqrt(p_a) psi_a or sqrt(lambda_i) v_i)
        .cost_and_grad(theta, A, kind)   with the gradient by one backward sweep
        .shift_gradient(theta, A, kind)  the same gradient by the parameter-shift rule
        .train(A, kind, seed, steps)     BFGS on ln C (same minimizers as C)
        .isometry(theta)                 W, 2^n x K
        .fidelities(theta, X)            trash fidelity q and reconstruction fidelity F_rec,
                                         Eq. (12-frec), for every row of X

All amplitudes are real because the ground states of the Lipkin model are.
Running the program checks the statements of Sec. 12.4, prints Table
12-training and draws Fig. 12-training.  40 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from optimize import minimize


class RealCircuit:
    def __init__(self, n_qubits, n_layers):
        self.n, self.L, self.dim = n_qubits, n_layers, 2 ** n_qubits
        self.n_params = n_qubits * (n_layers + 1)
        idx = np.arange(self.dim)
        perm = idx.copy()
        for q in range(n_qubits - 1):                    # CNOT_{q -> q+1} as a permutation
            perm = perm[idx ^ (((idx >> (n_qubits - 1 - q)) & 1) << (n_qubits - 2 - q))]
        self.perm, self.inv = perm, np.argsort(perm)

    def _ry(self, psi, q, t):
        T = psi.reshape(2 ** q, 2, -1)
        c, s = np.cos(t / 2), np.sin(t / 2)
        return np.stack([c * T[:, 0] - s * T[:, 1], s * T[:, 0] + c * T[:, 1]], axis=1).reshape(psi.shape)

    def run(self, theta, psi):
        t = np.reshape(theta, (self.L + 1, self.n))
        for l in range(self.L + 1):
            for q in range(self.n):
                psi = self._ry(psi, q, t[l, q])
            if l < self.L:
                psi = psi[self.perm]
        return psi

    def run_inverse(self, theta, phi):
        t = np.reshape(theta, (self.L + 1, self.n))
        for l in range(self.L, -1, -1):
            if l < self.L:
                phi = phi[self.inv]
            for q in range(self.n):
                phi = self._ry(phi, q, -t[l, q])
        return phi

    def overlap_gradient(self, theta, phi, eta):
        """2 <eta| dU/d theta_k |psi> for all k, given phi = U psi: undo the gates
        one at a time on both states; dR_y(t)/dt = R_y(t + pi)/2 = (-iY/2) R_y(t)."""
        t = np.reshape(theta, (self.L + 1, self.n))
        g = np.zeros_like(t)
        for l in range(self.L, -1, -1):
            if l < self.L:
                phi, eta = phi[self.inv], eta[self.inv]
            for q in range(self.n):                      # the R_y of one layer commute
                a, b = phi.reshape(2 ** q, 2, -1), eta.reshape(2 ** q, 2, -1)
                g[l, q] = np.sum(b[:, 1] * a[:, 0]) - np.sum(b[:, 0] * a[:, 1])
            for q in range(self.n):
                phi, eta = self._ry(phi, q, -t[l, q]), self._ry(eta, q, -t[l, q])
        return g.ravel()


class QuantumAutoencoder:
    def __init__(self, circuit, n_latent):
        self.circuit, self.n_A, self.n_B = circuit, n_latent, circuit.n - n_latent
        self.K = 2 ** n_latent
        trash = np.arange(circuit.dim) % 2 ** self.n_B
        zeros = self.n_B - np.array([bin(b).count("1") for b in trash])
        self.weight = {"global": (trash == 0).astype(float), "local": zeros / self.n_B}

    def cost(self, theta, A, kind="global"):
        return 1 - float(self.weight[kind] @ np.sum(self.circuit.run(theta, A) ** 2, axis=1))

    def cost_and_grad(self, theta, A, kind="global"):
        phi = self.circuit.run(theta, A)
        bad = (1 - self.weight[kind])[:, None] * phi     # C = <phi|(1 - Pi)|phi>, no cancellation
        return float(np.sum(bad * phi)), self.circuit.overlap_gradient(theta, phi, bad)

    def shift_gradient(self, theta, A, kind="global"):
        E = np.pi / 2 * np.eye(len(theta))
        return np.array([(self.cost(theta + e, A, kind) - self.cost(theta - e, A, kind)) / 2 for e in E])

    def train(self, A, kind="global", seed=0, steps=1000, spread=np.pi):
        theta = np.random.default_rng(seed).uniform(-spread, spread, self.circuit.n_params)
        def log_grad(t):
            f, g = self.cost_and_grad(t, A, kind)
            return g / f
        history = []
        theta, _, _ = minimize(lambda t: np.log(self.cost_and_grad(t, A, kind)[0]), theta,
                               grad=log_grad, maxiter=steps, gtol=1e-6, history=history)
        return theta, np.exp(history)

    def isometry(self, theta):
        return self.circuit.run_inverse(theta, np.eye(self.circuit.dim)[:, ::2 ** self.n_B])

    def fidelities(self, theta, X):
        phi = self.circuit.run(theta, X.T).reshape(self.K, 2 ** self.n_B, -1)   # phi_b: Eq. (12-branches)
        overlap = np.einsum("ka,kba->ba", phi[:, 0], phi)                        # <phi_0|phi_b>
        return overlap[0], np.sum(overlap ** 2, axis=0)


def factors(states):
    """Columns sqrt(lambda_i) v_i of the ensemble: rho = A A^T with at most rank(rho) columns."""
    U, s, _ = np.linalg.svd(states.T / np.sqrt(len(states)), full_matrices=False)
    return U * s


def best_encoder(A, n_latent, n_layers, seeds=range(4), kind="global", steps=600):
    """The run with the lowest global cost among several random starts, and the costs of all runs."""
    n = int(np.log2(len(A)))
    qae = QuantumAutoencoder(RealCircuit(n, n_layers), n_latent)
    runs = [qae.train(A, kind, seed, steps) for seed in seeds]
    costs = [qae.cost_and_grad(theta, A)[0] for theta, _ in runs]
    k = int(np.argmin(costs))
    return qae, runs[k][0], np.array(costs), runs


if __name__ == "__main__":
    from lipkin_family import LipkinFamily, ensemble, spectrum, tail
    fam = LipkinFamily()
    X = fam.states[fam.index("train")]
    lam, V = spectrum(ensemble(X))
    Ac, Ap = fam.compact() @ factors(X), fam.physical() @ factors(X)
    Xp = X @ fam.physical().T
    rng = np.random.default_rng(12)

    # 1. trash cost = linear autoencoder loss, bound, local/global inequality, fidelity bounds: any circuit
    worst = 0.0
    for trial in range(60):
        qae = QuantumAutoencoder(RealCircuit(8, 4), 1 + trial % 3)
        theta = rng.uniform(-np.pi, np.pi, qae.circuit.n_params)
        W = qae.isometry(theta)
        C = qae.cost(theta, Ap)
        linear = np.mean(np.sum((Xp - Xp @ W @ W.T) ** 2, axis=1))
        worst = max(worst, abs(C - linear))
        CL = qae.cost(theta, Ap, "local")
        q, F = qae.fidelities(theta, Xp)
        assert np.allclose(W.T @ W, np.eye(qae.K)) and C >= tail(lam, qae.K) - 1e-12
        assert CL <= C + 1e-12 <= qae.n_B * CL + 2e-12
        assert abs(q.mean() - (1 - C)) < 1e-12 and np.all(q ** 2 <= F + 1e-12) and np.all(F <= q + 1e-12)
    print(f"trash cost against linear autoencoder loss, 60 random encoders on 8 qubits: max |difference| = {worst:.1e}")
    assert worst < 1e-12

    # 2. backward sweep against the parameter-shift rule
    for kind in ("global", "local"):
        d = np.max(np.abs(qae.cost_and_grad(theta, Ap, kind)[1] - qae.shift_gradient(theta, Ap, kind)))
        print(f"gradient of the {kind} cost, backward sweep against parameter shift: {d:.1e}")
        assert d < 1e-12

    # 3. training
    print("\nTable 12-training: global trash cost after training from four random starts")
    print("encoding  n  n_A  L   P  cost     best       worst      eps_K")
    kept = {}
    for name, A, n_A, L, kind, steps in (
            ("compact", Ac, 1, 2, "global", 600), ("compact", Ac, 1, 3, "global", 600),
            ("compact", Ac, 1, 4, "global", 600), ("compact", Ac, 1, 4, "local", 600),
            ("compact", Ac, 2, 4, "global", 600), ("compact", Ac, 2, 6, "global", 600),
            ("physical", Ap, 1, 6, "global", 300), ("physical", Ap, 1, 6, "local", 300),
            ("physical", Ap, 2, 6, "global", 300), ("physical", Ap, 2, 6, "local", 300)):
        qae, theta, costs, runs = best_encoder(A, n_A, L, kind=kind, steps=steps)
        eps = tail(lam, qae.K)
        assert costs.min() > eps * (1 - 1e-6)
        kept[name, n_A, L, kind] = [h for _, h in runs]
        print(f"{name:8s} {qae.circuit.n:2d}  {n_A}   {L}  {qae.circuit.n_params:2d}  {kind:6s}  "
              f"{costs.min():.2e}   {costs.max():.2e}   {eps:.2e}")

    import matplotlib.pyplot as plt
    import bookplot
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, enc, title in zip(axes, ("compact", "physical"), ("three qubits (compact)", "eight qubits (Dicke states)")):
        L1, L2 = (4, 6) if enc == "compact" else (6, 6)
        for n_A, L, color in ((1, L1, "C0"), (2, L2, "C1")):
            for i, h in enumerate(kept[enc, n_A, L, "global"]):
                ax.loglog(np.arange(1, len(h) + 1), h, color=color, lw=1, label=f"$n_A={n_A}$" if i == 0 else None)
            ax.axhline(tail(lam, 2 ** n_A), color=color, ls=":", lw=1.2)
        ax.set_title(title, fontsize=10); ax.set_xlabel("BFGS iteration"); ax.legend(fontsize=8)
    axes[0].set_ylabel("trash cost $C$")
    fig.tight_layout(); bookplot.savefig(fig, 12, "training")
