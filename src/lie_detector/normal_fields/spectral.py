"""Normals of a surface from the eigenfunctions of its Laplacian (thesis, Section 2.3.3).

This is an application of the spectral exterior calculus, and is not part of the paper that
introduced it. It is limited to hypersurfaces, which have one normal at each point. Both
estimators return unit normals (N, n), whose sign is arbitrary at each point.
"""

import numpy as np


def tangent_projector(basis, points):
    """P_ab = grad(F_a) . grad(F_b) at each point, for the coordinates F_a.

    P is the orthogonal projector onto the tangent space, written in Euclidean
    coordinates: its eigenvalues are 1 on tangent directions and 0 on the normal.
    Returns an array (N, n, n).

    It uses the product rule
    grad(f) . grad(h) = [f Laplacian(h) + h Laplacian(f) - Laplacian(f h)] / 2
    with every product projected onto the basis. This is the same as contracting
    with the coefficients g_kij, but does not need to store them.
    """
    lam = basis.eigenvalues
    coefficients = basis.coefficients(points)
    f = basis.values(coefficients)
    laplacian_f = basis.values(lam[:, None] * coefficients)

    n = points.shape[1]
    projector = np.empty((len(points), n, n))
    for a in range(n):
        for b in range(a, n):
            first = basis.coefficients(f[:, a] * laplacian_f[:, b] + f[:, b] * laplacian_f[:, a])
            second = lam * basis.coefficients(f[:, a] * f[:, b])
            projector[:, a, b] = projector[:, b, a] = basis.values(first - second) / 2
    return projector


def projector_normals(basis, points):
    """Null direction of the tangent projector at each point."""
    return _smallest_eigenvector(tangent_projector(basis, points))


def eigenform_normals(calculus, points, n_forms, spectrum=None, truncated=False):
    """Normal complement of the ``n_forms`` smoothest eigenforms at each point.

    It is the direction n that minimises sum_r (n . v_r)^2, where v_r are the arrows
    of the eigenforms. With two forms on a surface this is their cross product,
    which is undefined where they are parallel; further forms remove that problem.
    ``truncated`` is passed to :meth:`SpectralExteriorCalculus.pushforward`.
    """
    if spectrum is None:
        spectrum = calculus.one_laplacian()
    arrows = calculus.pushforward(spectrum.eigenforms[:n_forms], points, truncated)
    return _smallest_eigenvector(np.einsum("rxa,rxb->xab", arrows, arrows))


def angle_error(normals, exact):
    """Angle in degrees between two fields of unit normals, regardless of sign."""
    cosine = np.abs(np.sum(normals * exact, axis=1))
    return np.degrees(np.arccos(np.clip(cosine, 0, 1)))


def _smallest_eigenvector(matrices):
    return np.linalg.eigh(matrices)[1][:, :, 0]
