"""Normal estimators, on the sphere with exact eigenfunctions and on point clouds."""

import numpy as np
import pytest
from analytic import sphere_basis

from lie_detector import normal_fields as normals
from lie_detector.spectral_calculus import SpectralExteriorCalculus


@pytest.fixture(scope="module")
def sphere():
    return sphere_basis(degree=6)


def test_tangent_projector_is_exact_on_the_sphere(sphere):
    basis, points = sphere
    exact = np.eye(3) - np.einsum("xa,xb->xab", points, points)
    np.testing.assert_allclose(normals.tangent_projector(basis, points), exact, atol=1e-10)


def test_projector_agrees_with_the_metric_of_the_calculus(sphere):
    basis, points = sphere
    calculus = SpectralExteriorCalculus(basis, n_frame=16)
    x, y = basis.coefficients(points)[:, :2].T
    np.testing.assert_allclose(
        basis.values(calculus.metric(x, y)),
        normals.tangent_projector(basis, points)[:, 0, 1], atol=1e-10,
    )


def test_eigenform_normals_on_the_sphere(sphere):
    """Two fields are parallel somewhere on a sphere, but the first six are not."""
    basis, points = sphere
    calculus = SpectralExteriorCalculus(basis, n_frame=16)
    spectrum = calculus.one_laplacian(tolerance=1e-10)
    estimate = normals.eigenform_normals(calculus, points, 6, spectrum)
    assert normals.angle_error(estimate, points).max() < 1e-4

    # With two forms, it is the cross product.
    v, w = (calculus.pushforward(form, points) for form in spectrum.eigenforms[:2])
    cross = np.cross(v, w)
    size = np.linalg.norm(cross, axis=1)
    keep = size > 0.1 * size.max()
    estimate = normals.eigenform_normals(calculus, points, 2, spectrum)
    assert normals.angle_error(estimate[keep], cross[keep] / size[keep, None]).max() < 1e-4


def test_local_pca_on_a_plane():
    xy = np.random.default_rng(0).uniform(size=(200, 2))
    points = np.column_stack([xy, xy @ [1, 2]])
    exact = np.tile(np.array([1, 2, -1]) / np.sqrt(6), (200, 1))
    assert normals.angle_error(normals.pca_normals(points, 2, 10)[:, 0], exact).max() < 1e-5
