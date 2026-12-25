"""Chapter 12, Sec. 12.2: linear and nonlinear classical autoencoders.

    linear_autoencoder(X, k, steps, lr)  an untied linear network x -> D E x trained by gradient
                                         descent on Eq. (12-aeloss); converges to uncentered PCA
    NonlinearAutoencoder(hidden, k)      a tanh network d-hidden-k-hidden-d on the class MLP of
                                         common/neuralnet.py, trained by BFGS; .fit, .encode,
                                         .decode, .reconstruct (normalized output)

The data are the training ground states of the Lipkin family (five amplitudes).
Prints the losses of Sec. 12.2 and draws Fig. 12-classical.  10 s.
"""
import sys, pathlib
root = pathlib.Path(__file__).resolve().parents[1]      # BookPrograms/
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)] + sorted(str(p) for p in root.iterdir() if p.is_dir())

import numpy as np

from neuralnet import MLP
from optimize import minimize


def linear_autoencoder(X, k, steps=20000, lr=0.2, rng=0):
    """Gradient descent on (1/M) sum_a |x_a - D E x_a|^2 with free E (k x d) and D (d x k);
    returns the two matrices and the loss."""
    rng = np.random.default_rng(rng)
    d = X.shape[1]
    S = X.T @ X / len(X)
    E, D = rng.normal(0, 0.3, (k, d)), rng.normal(0, 0.3, (d, k))
    for _ in range(steps):
        R = (np.eye(d) - D @ E) @ S                      # residual times data
        D, E = D + 2 * lr * R @ E.T, E + 2 * lr * D.T @ R
    M = np.eye(d) - D @ E
    return E, D, float(np.trace(M @ S @ M.T))


class NonlinearAutoencoder:
    def __init__(self, d, hidden=8, k=1, rng=0):
        self.net = MLP((d, hidden, k, hidden, d), rng=rng)

    def fit(self, X, steps=1500):
        """BFGS on the logarithm of the mean squared reconstruction error."""
        def grad(t):
            f, g = self.net.loss_and_grad(X, X, t)
            return g / f
        self.net.theta, f, self.iterations = minimize(
            lambda t: np.log(self.net.loss_and_grad(X, X, t)[0]), self.net.theta, grad=grad, maxiter=steps)
        self.loss = float(np.exp(f))
        return self

    def encode(self, X):
        Ws, bs = self.net._unpack(self.net.theta)
        return np.tanh(np.tanh(X @ Ws[0].T + bs[0]) @ Ws[1].T + bs[1])

    def decode(self, z):
        Ws, bs = self.net._unpack(self.net.theta)
        return np.tanh(z @ Ws[2].T + bs[2]) @ Ws[3].T + bs[3]

    def reconstruct(self, X):
        Y = self.net.forward(X)
        return Y / np.linalg.norm(Y, axis=1, keepdims=True)


def best_nonlinear(fam, seeds=range(4), **kw):
    """Several random starts; the validation couplings select the network."""
    X, Xv = fam.states[fam.index("train")], fam.states[fam.index("validation")]
    nets = [NonlinearAutoencoder(X.shape[1], rng=s, **kw).fit(X) for s in seeds]
    return min(nets, key=lambda m: m.net.loss_and_grad(Xv, Xv)[0])


if __name__ == "__main__":
    from lipkin_family import LipkinFamily, ensemble, spectrum, tail
    fam = LipkinFamily()
    X = fam.states[fam.index("train")]
    lam, V = spectrum(ensemble(X))
    print("linear autoencoder by gradient descent against the PCA bound")
    for k in (1, 2):
        for steps in (100, 1000, 20000):
            loss = linear_autoencoder(X, k, steps)[2]
            print(f"  k = {k}, {steps:5d} steps: loss {loss:.4e}, eps_k {tail(lam, k):.4e}")
            assert loss >= tail(lam, k) - 1e-14
        assert loss < 1.01 * tail(lam, k)
    ae = best_nonlinear(fam)
    z = ae.encode(fam.states)[:, 0]
    inside = fam.chi <= 0.75 * 2.4
    dz = np.diff(z[inside])
    print(f"nonlinear autoencoder, k = 1, {ae.net.n_params} parameters: training loss {ae.loss:.2e}")
    print("latent number monotonic in chi on the training range:", bool(np.all(dz > 0) or np.all(dz < 0)))

    import matplotlib.pyplot as plt
    import bookplot
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    V = V * np.sign(fam.states[0] @ V)                   # fix the signs of the eigenvectors
    Y = fam.states[inside] @ V
    zz = np.linspace(z[inside].min(), z[inside].max(), 200)
    curve = ae.decode(zz[:, None]) @ V
    ax[0].plot(X @ V[:, 0], X @ V[:, 1], "ko", ms=4, label="training states")
    ax[0].plot(Y[:, 0], 0 * Y[:, 0], "C0-", lw=3, alpha=0.6, label="linear, $k=1$")
    ax[0].plot(curve[:, 0], curve[:, 1], "C1-", label="nonlinear, $k=1$")
    ax[0].set_xlabel(r"$\langle v_1|\psi\rangle$"); ax[0].set_ylabel(r"$\langle v_2|\psi\rangle$"); ax[0].legend(fontsize=8, loc="center left")
    ax[1].plot(fam.chi, z, "C1-")
    ax[1].axvspan(1.8, 2.4, color="0.9"); ax[1].text(1.84, z.min(), "not trained", fontsize=8)
    ax[1].set_xlabel(r"coupling $\chi$"); ax[1].set_ylabel("latent number $z$")
    fig.tight_layout(); bookplot.savefig(fig, 12, "classical")
