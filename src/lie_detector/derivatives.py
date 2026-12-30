"""Derivatives of solutions, estimated from samples."""

from itertools import combinations_with_replacement
from math import factorial

import numpy as np
from scipy.spatial import cKDTree

from .normal_fields.local import batched_least_squares, gmls_frames


def derivatives_along_curves(x, u, window=3, degree=2):
    """du/dx along each curve, for arrays (n_curves, n_steps) with x increasing.

    Fits a polynomial to the ``window`` samples around each point. The default is the
    usual second order (central) difference. A higher degree is more accurate, and a
    wider window averages out noise.
    """
    n = x.shape[1]
    first = np.clip(np.arange(n) - window // 2, 0, n - window)
    stencil = first[:, None] + np.arange(window)
    offsets = x[:, stencil] - x[:, :, None]
    size = np.abs(offsets).max(axis=2, keepdims=True)
    powers = (offsets / size)[..., None] ** np.arange(degree + 1)
    weights = np.linalg.pinv(powers)[:, :, 1]
    return np.einsum("csw,csw->cs", weights, u[:, stencil]) / size[..., 0]


def gmls_derivatives(parameters, values, n_neighbours=30, degree=4):
    """Partial derivatives d(values)/d(parameters) from scattered data, (N, m, d).

    The points (parameters, values) form a manifold of dimension d, parametrised by its
    first d coordinates. For a family of solutions the parameters are the independent
    variables and the constants of integration.
    """
    d = parameters.shape[1]
    points = np.hstack([parameters, values])
    size = np.ptp(points, axis=0)
    tangents, _ = gmls_frames(points / size, d, n_neighbours, degree)
    tangents = tangents * size
    # Chain rule: (dv/dp) (dp/ds) = dv/ds, for the local coordinates s.
    return np.linalg.solve(tangents[:, :, :d], tangents[:, :, d:]).transpose(0, 2, 1)


def scattered_derivatives(parameters, values, order=2, n_neighbours=60, degree=6, at=None):
    """All partial derivatives up to ``order`` of one function u(x_1, ..., x_d).

    Fits a polynomial to the nearest neighbours of each point (N, d). The result
    (N, number of derivatives) starts with the first derivatives, and has the order
    x_1 x_1, x_1 x_2, ... of combinations_with_replacement. ``at`` selects the samples at
    which they are evaluated, by default all of them.
    """
    at = np.arange(len(parameters)) if at is None else at
    neighbours = cKDTree(parameters).query(parameters[at], n_neighbours)[1]
    d = parameters.shape[1]
    exponents = [c for r in range(1, degree + 1) for c in combinations_with_replacement(range(d), r)]
    wanted = [c for c in exponents if len(c) <= order]
    factorials = np.array([np.prod([factorial(c.count(v)) for v in range(d)]) for c in wanted])
    result = []
    for batch in np.array_split(np.arange(len(at)), neighbours.size // 300_000 + 1):
        offsets = parameters[neighbours[batch]] - parameters[at[batch], None]
        size = np.abs(offsets).max(axis=(1, 2))[:, None]
        tau = offsets / size[:, None]
        powers = np.stack([np.prod(tau[..., list(c)], axis=-1) for c in exponents], axis=-1)
        rise = values[neighbours[batch]] - values[at[batch], None]
        coefficients = batched_least_squares(powers, rise[..., None])[:, :len(wanted), 0]
        result.append(coefficients * factorials / size ** [len(c) for c in wanted])
    return np.concatenate(result)


def local_gradients(parameters, values, n_neighbours=200, degree=3):
    """Gradients (N, q, d) of q functions of d variables, and their standard errors.

    One polynomial fit for each function to the nearest neighbours of each point. The
    standard errors come from the residuals of the fit. They are infinite where the
    neighbours do not determine the polynomial.
    """
    N, d = parameters.shape
    neighbours = cKDTree(parameters).query(parameters, n_neighbours)[1]
    exponents = [c for r in range(degree + 1) for c in combinations_with_replacement(range(d), r)]
    K = len(exponents)
    if n_neighbours <= K:
        raise ValueError(f"a fit with {K} coefficients needs more than {n_neighbours} neighbours")
    gradients = np.zeros((N, values.shape[1], d))
    errors = np.full_like(gradients, np.inf)
    for batch in np.array_split(np.arange(N), neighbours.size // 300_000 + 1):
        offsets = parameters[neighbours[batch]] - parameters[batch, None]
        size = np.abs(offsets).max(axis=(1, 2))
        tau = offsets / size[:, None, None]
        powers = np.stack([np.prod(tau[..., list(c)], axis=-1) for c in exponents], axis=-1)
        rise = values[neighbours[batch]] - values[batch, None]
        R = np.linalg.qr(np.concatenate([powers, rise], axis=-1), mode="r")
        diagonal = np.abs(np.diagonal(R[:, :K, :K], axis1=1, axis2=2))
        good = diagonal.min(axis=1) > 1e-10 * diagonal.max(axis=1)
        inverse = np.linalg.inv(R[good, :K, :K])[:, 1:d + 1]
        slopes = inverse @ R[good, :K, K:]
        residual = np.linalg.norm(R[good, K:, K:], axis=1) / np.sqrt(n_neighbours - K)
        spread = np.linalg.norm(inverse, axis=2)
        gradients[batch[good]] = (slopes / size[good, None, None]).transpose(0, 2, 1)
        errors[batch[good]] = residual[:, :, None] * spread[:, None] / size[good, None, None]
    return gradients, errors
