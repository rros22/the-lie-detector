"""The linear problem that all the methods share, and how to read its solutions.

Every method expands an unknown in a list (dictionary) of functions, with coefficients
theta, and arrives at a linear system

    matrix @ theta = 0,

with one row or more for each data point. Its approximate solutions are the right singular
vectors with the smallest singular values. They are exact only for clean data, and their
number is read from the gap between the small singular values and the rest.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular, subspace_angles


@dataclass(frozen=True)
class LinearProblem:
    """Equations ``matrix`` theta = 0 for the fields (N, m, K), as null_space expects."""

    fields: np.ndarray
    matrix: np.ndarray


def null_space(problem, rescale=True):
    """Linear method. Returns the singular values, ascending, and coefficients (K, K).

    With ``rescale=False`` it minimises |G theta| for |theta| = 1. The result then
    depends on how each dictionary function is scaled. With ``rescale=True`` it
    minimises instead |G theta| / |s|, where |s| is the size of the field over all the
    data. This does not depend on the scaling, and each singular value is the sine of
    the angle between the field and the manifold, averaged over the data.
    """
    G = problem.matrix
    if not rescale:
        _, sigma, V = np.linalg.svd(G, full_matrices=False)
        return sigma[::-1], V[::-1].T
    S = problem.fields.reshape(-1, G.shape[1])
    scale = np.linalg.norm(S, axis=0)
    R = np.linalg.qr(S / scale, mode="r")
    _, sigma, V = np.linalg.svd(solve_triangular(R, (G / scale).T, trans="T").T, full_matrices=False)
    coefficients = solve_triangular(R, V[::-1].T) / scale[:, None]
    return sigma[::-1], coefficients


def constrained_null_space(problem, constraint, tolerance=1e-9):
    """Null space of the problem among the fields which satisfy the constraint exactly.

    The constraint contains no estimated quantities, so there is no reason to weigh it
    against the other equations: it is solved first. Returns the same as null_space.
    """
    scale = np.linalg.norm(problem.fields, axis=(0, 1))
    R = np.linalg.qr(constraint / scale, mode="r")
    _, sigma, V = np.linalg.svd(R)
    rank = np.sum(sigma > tolerance * sigma[0]) if sigma.size and sigma[0] > 0 else 0
    basis = V[rank:].T / scale[:, None]
    if not basis.shape[1]:
        raise ValueError("no field of the dictionary satisfies the constraint")
    sigma, theta = null_space(LinearProblem(problem.fields @ basis, problem.matrix @ basis))
    return sigma, basis @ theta


def field_angle(estimate, exact, fields):
    """Largest angle, in degrees, between two spaces of vector fields.

    ``estimate`` and ``exact`` hold the coefficients of the fields in their columns.
    They are compared as fields over the points where ``fields`` (N, D, K) is
    evaluated, and not as lists of coefficients.
    """
    S = fields.reshape(-1, fields.shape[2])
    a = S @ np.reshape(estimate, (S.shape[1], -1))
    b = S @ np.reshape(exact, (S.shape[1], -1))
    return np.degrees(subspace_angles(a, b).max())


def echelon(theta):
    """The same space of solutions, combined so that they are easy to read.

    ``theta`` holds solutions in its columns. If there are several, the singular vectors are
    arbitrary mixtures of them. In the result, each column has a coefficient equal to one
    where all the others have a zero.
    """
    theta = np.reshape(theta, (len(theta), -1))
    pivots = np.sort(qr(theta.T, pivoting=True, mode="r")[1][:theta.shape[1]])
    return theta @ np.linalg.inv(theta[pivots])


def closest(theta, known, fields):
    """The combinations of the solutions which are closest to some known fields.

    ``theta`` and ``known`` hold coefficients in their columns. As in field_angle, the
    distance is measured over the points where ``fields`` (N, D, K) is evaluated. The space
    of solutions does not change. Returns the coefficients of the combinations, and the
    angle in degrees between each known field and the space.
    """
    S = fields.reshape(-1, fields.shape[2])
    theta, known = (np.reshape(c, (S.shape[1], -1)) for c in (theta, known))
    target = S @ known
    combinations = theta @ np.linalg.lstsq(S @ theta, target, rcond=None)[0]
    miss = np.linalg.norm(S @ combinations - target, axis=0) / np.linalg.norm(target, axis=0)
    return combinations, np.degrees(np.arcsin(np.clip(miss, 0, 1)))


def formula(coefficients, labels, tolerance=1e-2):
    """A readable expression, without the terms smaller than ``tolerance`` times the largest."""
    keep = np.abs(coefficients) > tolerance * np.abs(coefficients).max()
    terms = []
    for c, label in zip(coefficients[keep], np.array(labels, dtype=object)[keep]):
        label = label.removeprefix("1 ") if label != "1" else ""
        number = "+ " if c > 0 else "- "
        if not label or f"{abs(c):.4g}" != "1":
            number += f"{abs(c):.4g} "
        terms.append((number + label).strip())
    return " ".join(terms).removeprefix("+ ")
