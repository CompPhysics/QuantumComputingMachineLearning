"""Lipkin project, Chapters 8–12. Predict the fraction of excited doublets.

Rows are states in the physical eight-spin basis, not five Dicke coefficients.
The exact target is diagonal in this basis, so direct readout is essential.
Both kernels below use state vectors available in the classroom simulation.
"""
from dataclasses import dataclass

import numpy as np


RIDGES = (1.e-8, 1.e-6, 1.e-4, 1.e-2, 1.)
SPLITS = ("train", "validation", "interpolation", "gap", "extrapolation")
FRACTION = np.array([bin(z).count("1") / 8 for z in range(256)])


def _states(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 256 or len(x) == 0:
        raise ValueError("Use a nonempty matrix of physical state rows (n, 256)")
    if not np.allclose(np.linalg.norm(x, axis=1), 1., atol=1.e-10, rtol=0):
        raise ValueError("Each state must have unit norm")
    return x


def _targets(y, x):
    y = np.asarray(y)
    if y.shape != (len(x),) or np.iscomplexobj(y) or not np.isfinite(y).all():
        raise ValueError("Supply one finite real target per row")
    return y


def _shots(n):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("Use a positive integer number of shots")
    return n


def occupation(states):
    """Mean Hamming weight divided by eight for each physical state."""
    return np.abs(_states(states))**2 @ FRACTION


def _gram(x, z, kernel):
    if kernel == "linear":
        # A linear kernel on computational probabilities. Global phases cancel.
        return np.abs(x)**2 @ (np.abs(z)**2).T
    if kernel == "fidelity":
        return np.abs(x.conj() @ z.T)**2
    raise ValueError("Choose 'linear' or 'fidelity'")


def _overlap_variance(k, alpha, shots_per_pair):
    k = k.clip(0, 1)
    return (k * (1 - k)) @ (alpha**2) / _shots(shots_per_pair)


@dataclass
class KernelFit:
    kernel: str
    train: np.ndarray
    alpha: np.ndarray
    ridge: float
    validation_rmse: float

    def predict(self, states):
        return _gram(_states(states), self.train, self.kernel) @ self.alpha

    def fidelity_sd(self, query_states, shots_per_pair):
        """Readout SD at fixed coefficients, with no training noise.

        Each independent all-zero test after inverse preparation has success
        probability K. Each prediction costs len(train)*shots_per_pair circuits.
        """
        if self.kernel != "fidelity":
            raise ValueError("The overlap circuit measures the fidelity kernel")
        k = _gram(_states(query_states), self.train, self.kernel)
        return np.sqrt(_overlap_variance(k, self.alpha, shots_per_pair))


def fit_kernel(x_train, y_train, x_val, y_val, kernel="fidelity", ridges=RIDGES,
               shots_per_pair=None):
    """Fit (K + ridge I) alpha = y without an intercept or validation refit.

    Default selection minimizes exact validation RMSE. For the fidelity
    kernel, supply shots_per_pair to include overlap measurement variance
    in the score, sqrt(mean squared bias + mean variance). Training stays exact.
    """
    if shots_per_pair is not None and kernel != "fidelity":
        raise ValueError("Shot-aware selection requires the fidelity kernel")
    train, val = _states(x_train), _states(x_val)
    y, target = _targets(y_train, train), _targets(y_val, val)
    grid = np.asarray(ridges, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any(grid <= 0):
        raise ValueError("The ridge grid needs finite positive values")
    gram = _gram(train, train, kernel)
    validation = _gram(val, train, kernel)
    best = None
    for ridge in grid:
        alpha = np.linalg.solve(gram + ridge * np.eye(len(train)), y)
        risk = (validation @ alpha - target)**2
        if shots_per_pair is not None:
            risk += _overlap_variance(validation, alpha, shots_per_pair)
        rmse = np.sqrt(risk.mean())
        if best is None or rmse < best.validation_rmse:
            best = KernelFit(kernel, train.copy(), alpha, float(ridge), float(rmse))
    return best


def compare_kernels(states, labels, targets, shots=1000, ridges=RIDGES):
    """Report split RMSE with ideal kernels and two direct-readout controls.

    The shots row is the square root of the expected split MSE. One shot
    measures the complete eight-bit string, retaining all spin correlations.
    """
    x, labels = _states(states), np.asarray(labels)
    y = _targets(targets, x)
    if labels.shape != y.shape or not np.isin(labels, SPLITS).all():
        raise ValueError("Use a Chapter 12 split label for each row")
    train, val = labels == "train", labels == "validation"
    # Freeze both predictors before evaluating any held-out errors.
    fits = {k: fit_kernel(x[train], y[train], x[val], y[val], k, ridges)
            for k in ("fidelity", "linear")}

    def score(mse):
        return {s: float(np.sqrt(mse[labels == s].mean())) for s in SPLITS
                if np.any(labels == s)}

    results = {}
    for k, model in fits.items():
        prediction = model.predict(x)
        results[k] = dict(prediction=prediction, ridge=model.ridge,
                          rmse=score((prediction - y)**2))
    direct = occupation(x)
    bias2 = (direct - y)**2
    variance = np.sum(np.abs(x)**2 * (FRACTION - direct[:, None])**2, axis=1)
    results["direct"] = dict(prediction=direct, rmse=score(bias2))
    results["shots"] = dict(shots=shots, rmse=score(bias2 + variance / _shots(shots)))
    return results
