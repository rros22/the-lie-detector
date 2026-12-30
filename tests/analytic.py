"""Manifolds whose Laplacian eigenfunctions are known in closed form.

With exact eigenfunctions, and quadrature that is exact for their products, every
SEC formula must hold to rounding error. This separates mistakes in the formulas
from the sampling error of diffusion maps.
"""

import numpy as np
from scipy.special import sph_harm_y

from lie_detector.spectral_calculus import LaplacianBasis


def fourier_modes(degree, angle):
    """Orthonormal 1, cos, sin, cos 2, ... for the uniform probability measure.

    Returns the functions, their derivatives and the eigenvalues.
    """
    functions, derivatives, eigenvalues = [np.ones_like(angle)], [np.zeros_like(angle)], [0]
    for k in range(1, degree + 1):
        cos, sin = np.sqrt(2) * np.cos(k * angle), np.sqrt(2) * np.sin(k * angle)
        functions += [cos, sin]
        derivatives += [-k * sin, k * cos]
        eigenvalues += [k**2, k**2]
    return np.array(functions).T, np.array(derivatives).T, np.array(eigenvalues, float)


def circle_basis(degree, n_points=64):
    """Returns the basis and the points of the unit circle."""
    angle = 2 * np.pi * np.arange(n_points) / n_points
    functions, _, eigenvalues = fourier_modes(degree, angle)
    basis = LaplacianBasis(functions, eigenvalues, np.full(n_points, 1 / n_points))
    return basis, np.column_stack([np.cos(angle), np.sin(angle)])


def flat_torus_basis(degree, n_side=16):
    """Returns the basis and the gradients (N, K, 2) of its functions."""
    angle = 2 * np.pi * np.arange(n_side) / n_side
    f, df, lam = fourier_modes(degree, angle)
    size = f.shape[1] ** 2

    functions = np.einsum("xi,yj->xyij", f, f).reshape(-1, size)
    d_theta = np.einsum("xi,yj->xyij", df, f).reshape(-1, size)
    d_phi = np.einsum("xi,yj->xyij", f, df).reshape(-1, size)
    eigenvalues = np.add.outer(lam, lam).ravel()

    order = np.argsort(eigenvalues, kind="stable")
    n_points = len(functions)
    basis = LaplacianBasis(
        functions[:, order], eigenvalues[order], np.full(n_points, 1 / n_points)
    )
    return basis, np.stack([d_theta, d_phi], axis=-1)[:, order]


def sphere_basis(degree, n_side=24):
    """Returns the real spherical harmonics and the points of the unit sphere."""
    z, z_weights = np.polynomial.legendre.leggauss(n_side)
    azimuth = 2 * np.pi * np.arange(2 * n_side) / (2 * n_side)
    polar, azimuth = (a.ravel() for a in np.meshgrid(np.arccos(z), azimuth, indexing="ij"))
    weights = np.repeat(z_weights / 2, 2 * n_side) / (2 * n_side)

    functions, eigenvalues = [], []
    for l in range(degree + 1):
        for m in range(-l, l + 1):
            harmonic = sph_harm_y(l, abs(m), polar, azimuth) * np.sqrt(4 * np.pi)
            functions.append(
                harmonic.real if m == 0
                else np.sqrt(2) * (harmonic.real if m > 0 else harmonic.imag)
            )
            eigenvalues.append(l * (l + 1))
    points = np.column_stack([
        np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)
    ])
    return LaplacianBasis(np.array(functions).T, np.array(eigenvalues, float), weights), points
