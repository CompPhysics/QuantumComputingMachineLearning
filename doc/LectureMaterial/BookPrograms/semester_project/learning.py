"""Part II. Learn a diagonal observable and a common encoding for each family.

Each row of amplitudes is an eight-qubit state. Only training and validation
rows enter select(). Testing uses the stored coefficients and isometries.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from families import diagonal, sector

PROGRAMS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROGRAMS / p) for p in ("chapter12", "lipkin_project")]
from project_kernels import KernelFit, fit_kernel
from staircase import staircase, encode

INTERMEDIATE = 16              # maximum directions at an internal staircase cut
LATENT = (2, 4)                # one or two latent qubits


def observable(name, x):
    """One complete Z string gives one bounded score, including all correlations."""
    return np.abs(x)**2 @ diagonal(name)


def known_parameter(values, y, query):
    """Interpolate two training labels or continue the nearest end secant."""
    values, y, query = map(np.asarray, (values, y, query))
    if (values.ndim != 1 or len(values) < 2 or y.shape != values.shape
            or not np.all(np.diff(values) > 0)):
        raise ValueError("Need at least two labels with strictly increasing parameters")
    j = np.searchsorted(values, query).clip(1, len(values)-1)
    fraction = (query - values[j-1]) / (values[j] - values[j-1])
    return y[j-1] + fraction * (y[j] - y[j-1])


def _states(x):
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != 256 or not len(x) or
            not np.allclose(np.linalg.norm(x, axis=1), 1., rtol=0., atol=1.e-10)):
        raise ValueError("Expected normalized eight-qubit state rows")
    return x


@dataclass
class Encoder:
    name: str
    basis: np.ndarray          # orthonormal columns spanning the accepted subspace
    loss: float                # mean rejection on the fitting inputs
    bound: float               # unrestricted optimum on those same inputs

    def evaluate(self, x):
        """Return rejection, absolute observable shift and sector leakage per input.

        Shift and leakage refer to the normalized decoded state conditioned on
        successful projection. Neither is defined when acceptance vanishes.
        """
        x = _states(x)
        codes = x @ self.basis.conj()
        success = np.sum(abs(codes)**2, axis=1).clip(0., 1.)
        valid = success > 1.e-14
        decoded = (codes[valid] @ self.basis.T) / np.sqrt(success[valid, None])
        shift, leakage = np.full((2, len(x)), np.nan)
        shift[valid] = abs(observable(self.name, decoded) - observable(self.name, x[valid]))
        outside = np.ones(256, dtype=bool)
        outside[sector(self.name)] = False
        leakage[valid] = np.sum(abs(decoded[:, outside])**2, axis=1)
        # Any effect with spectrum in [0,1] obeys the pure-state distance bound.
        assert np.all(shift[valid] <= np.sqrt(1 - success[valid]) + 1.e-8)
        return 1 - success, shift, leakage


def fit_encoder(name, x, latent=2, intermediate=INTERMEDIATE):
    """Train the Chapter 12 staircase, growing the register one qubit at a time."""
    x = _states(x)
    if (np.iscomplexobj(x) or latent not in LATENT or len(x) < latent or
            not isinstance(intermediate, (int, np.integer)) or intermediate < latent):
        raise ValueError("Use real states, K=2 or 4 and at least K examples and directions")
    columns = x.T / np.sqrt(len(x))
    gates, lost = staircase(columns, 8, intermediate, latent)
    basis = encode(gates, np.eye(256)).T
    np.testing.assert_allclose(basis.T @ basis, np.eye(latent), atol=1.e-11)
    tail = np.linalg.svd(columns, compute_uv=False)[latent:]
    # At rank below K, internal discarded weights can sum to a tiny negative number.
    loss = float((1. - np.sum(abs(x @ basis)**2, axis=1)).clip(0., 1.).mean())
    np.testing.assert_allclose(lost.sum(), loss, atol=1.e-11, rtol=0)
    assert loss >= tail @ tail - 1.e-11
    return Encoder(name, basis, loss, float(tail @ tail))


def _check(banks, part, name=None):
    if 0 not in banks:
        raise ValueError("Include the exact control with key 0")
    reference = banks[0]
    for d, b in banks.items():
        if (b.cap != d or b.name != reference.name or (name and name != b.name)
                or not np.all(b.labels == part)
                or not np.array_equal(b.index, reference.index)
                or not np.array_equal(b.values, reference.values)):
            raise ValueError("Mismatched model, split, cap or parameter grid")
        b.validate()


@dataclass
class Plan:
    name: str
    kernels: dict
    encoders: dict
    selected: object           # (preparation cap D, latent dimension K) or None
    validation: list
    per_pair: int
    tolerance: float
    train_values: np.ndarray
    train_y: np.ndarray


def select(train, validation, tolerance=.001, per_pair=1000):
    """Select ridges and choose the smallest eligible K, then the smallest D.

    A source of numerical rank below K leaves arbitrary latent directions.
    Report its scores for diagnosis, but never select that completion.
    """
    _check(train, "train")
    name = train[0].name
    _check(validation, "validation", name)
    if (train.keys() != validation.keys() or not np.isfinite(tolerance)
            or not 0 <= tolerance <= 1
            or np.intersect1d(train[0].index, validation[0].index).size):
        raise ValueError("Check caps, disjoint splits and the rejection tolerance")
    y = observable(name, train[0].states)
    yv = observable(name, validation[0].states)
    kernels, encoders, summary, passing = {}, {}, [], []
    for d, src in train.items():
        args = (src.states, y, validation[d].states, yv)
        kernels[d] = {"linear": fit_kernel(*args, kernel="linear"),
                      "ideal": fit_kernel(*args),
                      "finite": fit_kernel(*args, shots_per_pair=per_pair)}
        columns = src.states.T / np.sqrt(len(src.states))
        rank = int(np.linalg.matrix_rank(columns, tol=1.e-10))
        for k in LATENT:
            enc = fit_encoder(name, src.states, k)
            encoders[d, k] = enc
            matched = enc.evaluate(train[0].states)[0].mean()
            val = enc.evaluate(validation[0].states)[0].mean()
            summary.append(dict(D=int(d), K=k, rank=rank, fit=enc.loss, exact_train=float(matched),
                                exact_validation=float(val), source_bound=enc.bound))
            if d and rank >= k and val <= tolerance:
                passing.append((int(d), k))
    selected = min(passing, key=lambda pair: (pair[1], pair[0]), default=None)
    return Plan(name, kernels, encoders, selected, summary, int(per_pair),
                float(tolerance), train[0].values.copy(), y)


def score(plan, banks, part):
    """Evaluate frozen predictors and encoders. No test fit or clipping.

    All predictors target exact labels. Columns ending in _shots report
    sqrt(mean(bias**2 + variance)) conditional on noiseless training.
    Encoders are tested on exact physical inputs for every source D.
    """
    _check(banks, part, plan.name)
    if plan.kernels.keys() != banks.keys():
        raise ValueError("Use the same sources as in model selection")
    reference = banks[0].states
    truth = observable(plan.name, reference)
    baseline = known_parameter(plan.train_values, plan.train_y, banks[0].values)
    baseline_rmse = np.sqrt(np.mean((baseline - truth)**2))
    regression, compression = [], []
    for d, fits in plan.kernels.items():
        x = banks[d].states
        direct = observable(plan.name, x)
        copies = len(plan.train_y) * plan.per_pair
        var = np.sum(abs(x)**2 * (diagonal(plan.name) - direct[:, None])**2, axis=1)
        direct_err = (direct - truth)**2
        row = dict(split=part, D=d, known_parameter=baseline_rmse,
                   direct=np.sqrt(direct_err.mean()),
                   direct_shots=np.sqrt(np.mean(direct_err + var/copies)))
        for key, fit in fits.items():
            mse = (fit.predict(x) - truth)**2
            row[key] = np.sqrt(mse.mean())
            if key != "linear":
                sd = fit.fidelity_sd(x, plan.per_pair)
                row[key+"_shots"] = np.sqrt(np.mean(mse + sd**2))
        regression.append(row)
        for k in LATENT:
            loss, shift, leakage = plan.encoders[d, k].evaluate(reference)
            compression.append(dict(split=part, D=d, K=k, rejection=loss.mean(),
                                    worst=loss.max(), accepted_shift=shift.mean(),
                                    accepted_leakage=leakage.mean(),
                                    selected=(d, k) == plan.selected))
    return regression, compression


def save_plan(plan, out):
    """Archive numerical arrays separately from human-readable decisions."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    decision = dict(name=plan.name, selected_D_K=plan.selected, tolerance=plan.tolerance,
                    per_pair=plan.per_pair, intermediate=INTERMEDIATE,
                    ridges={str(d): {key: fit.ridge for key, fit in models.items()}
                            for d, models in plan.kernels.items()})
    (out/"choices.json").write_text(json.dumps(decision, indent=2)+"\n", encoding="utf-8")
    data = {"choices": json.dumps(decision), "validation": json.dumps(plan.validation),
            "train_values": plan.train_values, "train_y": plan.train_y}
    for d, models in plan.kernels.items():
        data[f"x_{d}"] = models["ideal"].train
        for k in LATENT:
            data[f"basis_{d}_{k}"] = plan.encoders[d, k].basis
        for key, fit in models.items():
            data[f"alpha_{d}_{key}"] = fit.alpha
            data[f"val_{d}_{key}"] = fit.validation_rmse
    np.savez_compressed(out/"frozen.npz", **data)


def load_plan(out):
    """Reconstruct the fitted maps without re-running the optimization."""
    out = Path(out)
    kernels, encoders = {}, {}
    with np.load(out/"frozen.npz", allow_pickle=False) as data:
        dec = json.loads(str(data["choices"]))
        if dec != json.loads((out/"choices.json").read_text(encoding="utf-8")):
            raise ValueError("choices.json disagrees with the saved fit")
        for cap, ridges in dec["ridges"].items():
            d = int(cap)
            kernels[d] = {}
            train = data[f"x_{d}"]
            for key, ridge in ridges.items():
                kernels[d][key] = KernelFit(
                    "linear" if key == "linear" else "fidelity", train,
                    data[f"alpha_{d}_{key}"], ridge, float(data[f"val_{d}_{key}"]))
        summary = json.loads(str(data["validation"]))
        for r in summary:
            d, k = r["D"], r["K"]
            encoders[d, k] = Encoder(dec["name"], data[f"basis_{d}_{k}"],
                                     r["fit"], r["source_bound"])
        choice = dec["selected_D_K"]
        return Plan(dec["name"], kernels, encoders, tuple(choice) if choice else None,
                    summary, dec["per_pair"], dec["tolerance"],
                    data["train_values"], data["train_y"])


def verify_training(plan, train):
    """Refuse to combine a frozen fit with replaced training preparations."""
    _check(train, "train", plan.name)
    if (train.keys() != plan.kernels.keys()
            or not np.array_equal(train[0].values, plan.train_values)
            or any(not np.array_equal(plan.kernels[d]["ideal"].train, b.states)
                   for d, b in train.items())):
        raise ValueError("Training data changed after fitting. Repeat the fit stage.")
