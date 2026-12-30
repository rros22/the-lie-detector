"""Normals from the neighbours of each point, or from an equation fitted to the data.

A manifold of dimension d in R^D has D - d independent normals at each point. All
functions return an orthonormal set of them, as an array (N, D - d, D). The choice of
set is arbitrary, but the symmetries do not depend on it (see symmetries.py in the Lie detector).

    pca_normals       directions of least variance among the nearest neighbours
    gmls_normals      refines the PCA tangent space with a local polynomial fit, as in
                      Kreider, Harlim and Huang, arXiv:2511.09779
    equation_normals  fits an implicit equation to all the data and differentiates it,
                      as in the code published by the same authors
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy.spatial import cKDTree


def pca_normals(points, dimension, n_neighbours=30):
    neighbours = _neighbours(points, n_neighbours)
    return np.concatenate([
        _pca_frames(points, neighbours[batch], dimension)[1] for batch in _batches(neighbours)
    ])


def gmls_normals(points, dimension, n_neighbours=30, degree=4, n_iterations=3):
    return gmls_frames(points, dimension, n_neighbours, degree, n_iterations)[1]


def gmls_frames(points, dimension, n_neighbours=30, degree=4, n_iterations=3):
    """Orthonormal tangents (N, d, D) and normals (N, D - d, D)."""
    neighbours = _neighbours(points, n_neighbours)
    frames = [
        _gmls_batch(points, batch, neighbours[batch], dimension, degree, n_iterations)
        for batch in _batches(neighbours)
    ]
    tangents, normals = zip(*frames)
    return np.concatenate(tangents), np.concatenate(normals)


def _gmls_batch(points, batch, neighbours, dimension, degree, n_iterations):
    tangents, normals = _pca_frames(points, neighbours, dimension)
    offsets = points[neighbours] - points[batch, None]
    for _ in range(n_iterations):
        # The manifold is locally a graph over its tangent plane: s = q(tau), q(0) = 0.
        tau = np.einsum("nkD,ndD->nkd", offsets, tangents)
        s = np.einsum("nkD,ncD->nkc", offsets, normals)
        size = np.abs(tau).max(axis=(1, 2), keepdims=True)
        powers = _powers(tau / size, degree)
        coefficients = batched_least_squares(powers, s)
        slope = coefficients[:, :dimension] / size  # dq/dtau at the point, (N, d, D - d)
        tangents = tangents + np.einsum("ndc,ncD->ndD", slope, normals)
        tangents, normals = _split(tangents)
    return tangents, normals


def equation_normals(points, library, gradient, n_equations=1, n_normals=None):
    """Normals from the equations sum_k h_k phi_k(z) = 0 which best fit the data.

    ``library(points)`` gives the values (N, L), and ``gradient(points)`` their
    gradients (N, L, D). The equations are the ``n_equations`` smallest singular
    vectors of the library. There may be more equations than normals (if F = 0 on the
    data so is xF), and then the ``n_normals`` main directions of the gradients are kept.
    """
    values = library(points)
    scale = np.linalg.norm(values, axis=0)
    h = np.linalg.svd(values / scale, full_matrices=False)[2][-n_equations:] / scale
    gradients = np.einsum("eL,nLD->neD", h, gradient(points))
    return np.linalg.svd(gradients, full_matrices=False)[2][:, :n_normals or n_equations]


def polynomial_library(n_variables, degree):
    """Values and gradients of all monomials up to a total degree."""
    exponents = np.array([
        np.bincount(c, minlength=n_variables)
        for r in range(degree + 1)
        for c in map(list, combinations_with_replacement(range(n_variables), r))
    ] if n_variables else [], dtype=int)

    def values(z):
        return np.prod(z[:, None] ** exponents, axis=2)

    def gradient(z):
        columns = []
        for v in range(n_variables):
            lowered = exponents.copy()
            lowered[:, v] = np.maximum(lowered[:, v] - 1, 0)
            columns.append(exponents[:, v] * np.prod(z[:, None] ** lowered, axis=2))
        return np.stack(columns, axis=-1)

    return values, gradient


# ----------------------------------------------------------------------------

def _neighbours(points, n_neighbours):
    return cKDTree(points).query(points, n_neighbours)[1]


def _batches(neighbours, size=300_000):
    """Groups of points whose neighbourhoods add up to ``size``, to limit the memory."""
    n, k = neighbours.shape
    return np.array_split(np.arange(n), n * k // size + 1)


def _pca_frames(points, neighbours, dimension):
    cloud = points[neighbours]
    cloud = cloud - cloud.mean(axis=1, keepdims=True)
    vectors = np.linalg.eigh(np.einsum("nkD,nkE->nDE", cloud, cloud))[1]
    vectors = vectors[:, :, ::-1].transpose(0, 2, 1)
    return vectors[:, :dimension], vectors[:, dimension:]


def batched_least_squares(A, b):
    """Least squares solution of A x = b, for stacks of matrices.

    Uses a QR factorisation, and the slower pseudoinverse where A is rank deficient.
    """
    n = A.shape[-1]
    R = np.linalg.qr(np.concatenate([A, b], axis=-1), mode="r")
    diagonal = np.abs(np.diagonal(R[:, :n, :n], axis1=1, axis2=2))
    regular = diagonal.min(axis=1) > 1e-12 * diagonal.max(axis=1)
    x = np.empty((len(A), n, b.shape[-1]))
    x[regular] = np.linalg.solve(R[regular, :n, :n], R[regular, :n, n:])
    x[~regular] = np.linalg.pinv(A[~regular]) @ b[~regular]
    return x


def _split(tangents):
    """Orthonormal bases of the span of the tangents, and of its complement."""
    basis = np.linalg.svd(tangents)[2]
    d = tangents.shape[1]
    return basis[:, :d], basis[:, d:]


def _powers(tau, degree):
    """Monomials of degree 1 to ``degree``, with the linear ones first."""
    d = tau.shape[-1]
    return np.stack([
        np.prod(tau[..., list(c)], axis=-1)
        for r in range(1, degree + 1)
        for c in combinations_with_replacement(range(d), r)
    ], axis=-1)
