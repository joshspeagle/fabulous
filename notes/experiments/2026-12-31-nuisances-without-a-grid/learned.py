"""The learned functions of ν to maximize, read from a fitted calibrator without a nuisance grid.

ν is in the unit box here and in its own range in the cases. Each function takes ν (T, m, q) and
returns values (T, m), one row per problem.
"""

from typing import Any

import numpy as np
import torch
from cases import LEVEL, Counts, Floats, Gaussian
from search import Objective

_LEVELS = np.array([LEVEL])
_ROWS = 200_000


def _pairs(theta: Floats, box: Floats, nu: Floats) -> Floats:
    # each problem's θ beside its values of ν, in their own range, (T m, 1 + q)
    low, high = box.T
    inside = (low + (high - low) * nu).reshape(-1, nu.shape[2])
    return np.column_stack([np.repeat(theta, nu.shape[1]), inside])


def cutoffs(case: Gaussian | Counts, calibrator: Any, theta: Floats) -> Objective:
    """ĉ(θ, ν) at θ (T,), before a discrete statistic's cutoffs are moved to its values."""
    method = calibrator._fitted.method

    def function(nu: Floats) -> Floats:
        pairs = _pairs(theta, case.box, nu)
        starts = range(0, len(pairs), _ROWS)
        values = [method.critical_values(pairs[i : i + _ROWS], _LEVELS)[:, 0] for i in starts]
        return np.concatenate(values).reshape(nu.shape[:2])

    return function


def pvalues(case: Gaussian | Counts, calibrator: Any, theta: Floats, t: Floats) -> Objective:
    """p̂(t; θ, ν) for problems with statistics t (T,) at θ (T,)."""
    method = calibrator._fitted.method

    def function(nu: Floats) -> Floats:
        pairs, read = _pairs(theta, case.box, nu), np.repeat(t, nu.shape[1])
        starts = range(0, len(pairs), _ROWS)
        values = [method.pvalues(read[None, i : i + _ROWS], pairs[i : i + _ROWS]) for i in starts]
        return np.concatenate(values, axis=1).reshape(nu.shape[:2])

    return function


def gradient(case: Gaussian, calibrator: Any, theta: Floats) -> Objective:
    """The direction in which ĉ(θ, ν) increases fastest in ν, (T, m, q), by PyTorch.

    For "pvalue", ĉ is where Ĝ(· ∣ θ, ν) falls to α, so it increases with Ĝ at that cutoff.
    """
    method = calibrator._fitted.method
    quantile = method.name == "quantile"

    def function(nu: Floats) -> Floats:
        pairs = _pairs(theta, case.box, nu)
        model = method.models[0] if quantile else method.model
        inputs = torch.from_numpy(model.scaler_.transform(pairs)).requires_grad_()
        if quantile:
            value = model.networks_[0](inputs)
        else:
            z = model._z(method.critical_values(pairs, _LEVELS)[:, 0])
            out = model.network_(inputs)
            positive = torch.nn.functional.softplus(out[:, 1:])
            value = model._logit((out[:, 0], positive[:, 0], positive[:, 1:]), z)
        value.sum().backward()
        return inputs.grad.numpy()[:, 1:].reshape(nu.shape)

    return function
