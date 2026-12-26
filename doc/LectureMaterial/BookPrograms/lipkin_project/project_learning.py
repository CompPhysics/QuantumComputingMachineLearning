"""Part II. Fit on the saved preparations, then freeze both decisions.

All rows are physical states. The singular-value bound, operator and scores
are uncentered. Dense projectors provide an eight-spin simulation control.
"""
from dataclasses import dataclass
import numpy as np
from project_states import UP
from project_kernels import fit_kernel, occupation
from staircase import staircase, encode


@dataclass
class Encoder:
    basis: np.ndarray   # columns span the input subspace accepted on zero trash
    loss: float
    bound: float

    def evaluate(self, x):
        """Rejection and population shift after successful decode.

        x contains state rows. A zero-success input has no conditional output.
        """
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != 256 or not len(x):
            raise ValueError("Expected a nonempty matrix of eight-spin states")
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., rtol=0, atol=1.e-10)
        codes = x @ self.basis.conj()
        survival = np.sum(abs(codes)**2, axis=1).clip(0., 1.)
        valid = survival > 1.e-14
        projected = (codes @ self.basis.T)[valid] / np.sqrt(survival[valid, None])
        shift = np.full(len(x), np.nan)
        if valid.any():
            shift[valid] = abs(occupation(projected) - occupation(x[valid]))
            # The population operator has spectrum in [0,1].
            assert np.all(shift[valid] <= np.sqrt(1 - survival[valid]) + 1.e-8)
        return 1 - survival, shift


def fit_encoder(x, latent=2):
    """Eight intermediate directions and K=2 or 4 final directions."""
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != 256 or len(x) < latent
            or np.iscomplexobj(x) or latent not in (2, 4)):
        raise ValueError("Expected real eight-spin states and K=2 or K=4")
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1., rtol=0, atol=1.e-10)
    columns = x.T / np.sqrt(len(x))
    gates, lost = staircase(columns, 8, 8, latent)
    # Compute all accepted coordinates once, using the linear map on basis states.
    basis = encode(gates, np.eye(256)).T
    np.testing.assert_allclose(basis.T @ basis, np.eye(latent), atol=1.e-11)
    tail = np.linalg.svd(columns, compute_uv=False)[latent:]
    bound = tail @ tail
    encoder = Encoder(basis, float(lost.sum()), float(bound))
    np.testing.assert_allclose(encoder.loss, encoder.evaluate(x)[0].mean(), atol=1.e-11)
    assert encoder.loss >= bound - 1.e-11
    return encoder


def require_split(banks, part):
    """Prevent accidental use of another split, mismatched caps or shifted rows."""
    if not banks or 0 not in banks:
        raise ValueError("Include the exact control (key 0)")
    for cap, source in banks.items():
        if (source.cap != cap or not np.all(source.labels == part)
                or not np.array_equal(source.index, banks[0].index)):
            raise ValueError("The source, control, or split does not match")
        source.validate()


@dataclass
class Plan:
    kernels: dict
    encoders: dict
    selected: object     # (preparation cap, latent dimension) or None
    validation: list
    per_pair: int
    train_chi: np.ndarray
    train_y: np.ndarray


def known_coupling(chi, y, query):
    """Use two bracketing labels, continuing the end secants outside the grid.

    This control assumes the coupling is supplied. It needs no query state.
    """
    chi, y, query = map(np.asarray, (chi, y, query))
    if (chi.ndim != 1 or len(chi) < 2 or y.shape != chi.shape
            or not np.all(np.diff(chi) > 0)):
        raise ValueError("Supply labels at two or more strictly increasing couplings")
    j = np.searchsorted(chi, query).clip(1, len(chi)-1)
    fraction = (query - chi[j-1]) / (chi[j] - chi[j-1])
    return y[j-1] + fraction * (y[j] - y[j-1])


def select(train, validation, tolerance=.001, per_pair=1000):
    """Only training and validation data enter this interface.

    Choose each ridge on validation. Choose the smallest latent register,
    then the smallest nonzero D, satisfying the exact validation requirement.
    The exact source provides a control, never an eligible DMRG candidate.
    """
    require_split(train, "train")
    require_split(validation, "validation")
    if train.keys() != validation.keys() or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Check caps and validation tolerance")
    y = occupation(train[0].states)
    yv = occupation(validation[0].states)
    kernels, encoders, summary, passing = {}, {}, [], []
    for d, src in train.items():
        args = (src.states, y, validation[d].states, yv)
        kernels[d] = {"linear": fit_kernel(*args, kernel="linear"),
                      "ideal": fit_kernel(*args),
                      "finite": fit_kernel(*args, shots_per_pair=per_pair)}
        for k in (2, 4):
            enc = fit_encoder(src.states, k)
            encoders[d, k] = enc
            matched = enc.evaluate(train[0].states)[0].mean()
            val = enc.evaluate(validation[0].states)[0].mean()
            summary.append(dict(D=d, K=k, fit=enc.loss, exact_train=matched,
                                exact_validation=val, source_bound=enc.bound))
            if d and val <= tolerance:
                passing.append((d, k))
    selected = min(passing, key=lambda pair: (pair[1], pair[0]), default=None)
    return Plan(kernels, encoders, selected, summary, per_pair, train[0].chi.copy(), y)


def score(plan, banks, part):
    """Use only frozen models. No refitting, threshold tuning or clipping.

    Kernel targets are exact populations, even for approximate input states.
    Encoder quality is scored on exact physical states. The finite-shot
    columns are square roots of expected MSEs, conditional on ideal training.
    """
    require_split(banks, part)
    if plan.kernels.keys() != banks.keys():
        raise ValueError("Use the same sources as in model selection")
    reference = banks[0].states
    truth = occupation(reference)
    baseline = known_coupling(plan.train_chi, plan.train_y, banks[0].chi)
    coupling_rmse = np.sqrt(np.mean((baseline - truth)**2))
    regression, compression = [], []
    for d, fits in plan.kernels.items():
        x = banks[d].states
        direct = occupation(x)
        copies = len(fits["ideal"].train) * plan.per_pair
        var = np.sum(abs(x)**2 * (UP - direct[:, None])**2, axis=1)
        direct_err = (direct - truth)**2
        row = dict(split=part, D=d, known_chi=coupling_rmse, direct=np.sqrt(direct_err.mean()),
                   direct_shots=np.sqrt(np.mean(direct_err + var/copies)))
        for name, fit in fits.items():
            mse = (fit.predict(x) - truth)**2
            row[name] = np.sqrt(mse.mean())
            if name != "linear":
                sd = fit.fidelity_sd(x, plan.per_pair)
                row[name+"_shots"] = np.sqrt(np.mean(mse + sd**2))
        regression.append(row)
        for k in (2, 4):
            loss, shift = plan.encoders[d, k].evaluate(reference)
            compression.append(dict(split=part, D=d, K=k, rejection=loss.mean(),
                                    worst=loss.max(), accepted_shift=shift.mean(),
                                    selected=(d, k) == plan.selected))
    return regression, compression
