import numpy as np
import pytest
import sympy as sp

from lie_detector.derivatives import derivatives_along_curves, gmls_derivatives, scattered_derivatives
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import equation_normals, gmls_normals, pca_normals, polynomial_library
from lie_detector.normal_fields.local import batched_least_squares
from lie_detector.null_space import field_angle, null_space
from lie_detector.symmetries import SymmetryProblem


def exact_normals(gradients):
    """Orthonormal normals from gradients (N, n_equations, D)."""
    return np.linalg.svd(gradients, full_matrices=False)[2]


def test_prolongation_matches_the_textbook_formulas():
    jet = JetSpace("x", "u", 2)
    x, u = sp.symbols("x u")
    p, q = sp.symbols("u_x u_xx")
    # Rotation: zeta_1 = 1 + u_x^2, zeta_2 = 3 u_x u_xx (Olver, Example 2.38).
    rotation = jet.prolong({x: -u, u: x})
    assert [sp.simplify(a - b) for a, b in zip(rotation, [-u, x, 1 + p**2, 3 * p * q])] == [0] * 4


def test_first_order_prolongation_for_two_dependent_variables():
    jet = JetSpace("t", "x y", 1)
    x, y, x_t, y_t = sp.symbols("x y x_t y_t")
    assert jet.names == ["t", "x", "y", "x_t", "y_t"]
    assert jet.prolong({x: -y, y: x}) == [0, -y, x, -y_t, x_t]


def heat_problem():
    """Exact jets of a family of solutions, and the gradient of u_t - u_xx."""
    jet = JetSpace("t x", "u", 2)
    rng = np.random.default_rng(0)
    z = rng.uniform(-1, 1, (2000, len(jet.names)))
    z[:, jet.names.index("u_t")] = z[:, jet.names.index("u_xx")]
    normal = np.zeros((2000, 1, len(jet.names)))
    normal[:, 0, jet.names.index("u_t")] = 1
    normal[:, 0, jet.names.index("u_xx")] = -1
    return jet, z, exact_normals(normal)


def test_heat_equation_has_the_known_affine_symmetries():
    # Translations in t, x and u, scaling of u, parabolic scaling, and u -> u + x.
    # (The last one, and the constant, come from adding the solutions x and 1.)
    jet, z, normals = heat_problem()
    t, x, u = sp.symbols("t x u")
    fields = jet.dictionary(monomials([t, x, u], 1))
    sigma, theta = null_space(SymmetryProblem(fields(z), normals))
    assert np.sum(sigma < 1e-12) == 6
    known = np.zeros((12, 1))
    for label, value in (("t d/dt", 2), ("x d/dx", 1)):
        known[fields.labels.index(label)] = value
    space = theta[:, :6]
    assert np.linalg.norm(known - space @ np.linalg.lstsq(space, known, rcond=None)[0]) < 1e-10


def stuart_landau(n=4000):
    """Points on the two equations of the Stuart-Landau oscillator, with exact normals."""
    t, x, y = sp.symbols("t x y")
    f = [-x * (x**2 + y**2 - 1) + y, -y * (x**2 + y**2 - 1) - x]
    rng = np.random.default_rng(1)
    base = rng.uniform(-1, 1, (n, 3))
    velocity = np.stack(sp.lambdify([t, x, y], f, "numpy")(*base.T), axis=1)
    jacobian = sp.lambdify([t, x, y], [[sp.diff(g, v) for v in (t, x, y)] for g in f], "numpy")
    gradients = np.zeros((n, 2, 5))
    for e, row in enumerate(jacobian(*base.T)):
        for v, value in enumerate(row):
            gradients[:, e, v] = -value
        gradients[:, e, 3 + e] = 1
    return JetSpace("t", "x y", 1), np.hstack([base, velocity]), exact_normals(gradients)


def test_system_with_two_normals_and_any_choice_of_them():
    jet, z, normals = stuart_landau()
    fields = jet.dictionary(monomials(jet.independent + jet.dependent, 1))
    sigma, theta = null_space(SymmetryProblem(fields(z), normals))
    assert np.sum(sigma < 1e-12) == 2  # translation in t, and rotation
    angle = np.random.default_rng(2).uniform(0, 2 * np.pi, len(z))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    other = np.einsum("abn,nbD->naD", rotation, normals)
    sigma_other, _ = null_space(SymmetryProblem(fields(z), other))
    np.testing.assert_allclose(sigma_other, sigma, atol=1e-13)


def test_more_equations_than_normals():
    """Eight cubic polynomials vanish on the oscillator, which has two normals."""
    _, z, exact = stuart_landau()
    normals = equation_normals(z, *polynomial_library(5, 3), n_equations=8, n_normals=2)
    overlap = np.linalg.svd(normals @ exact.transpose(0, 2, 1))[1]
    np.testing.assert_allclose(overlap, 1, atol=1e-8)


def paraboloid(n=3000):
    xy = np.random.default_rng(3).uniform(-1, 1, (n, 2))
    z = np.column_stack([xy, 0.5 * xy[:, 0] ** 2 - xy[:, 0] * xy[:, 1]])
    gradient = np.column_stack([-xy[:, 0] + xy[:, 1], xy[:, 0], np.ones(n)])
    return z, gradient / np.linalg.norm(gradient, axis=1, keepdims=True)


@pytest.mark.parametrize("method, tolerance", [("pca", 8), ("gmls", 1e-3), ("equation", 1e-6)])
def test_normals_of_a_paraboloid(method, tolerance):
    z, exact = paraboloid()
    normals = {
        "pca": lambda: pca_normals(z, 2),
        "gmls": lambda: gmls_normals(z, 2, n_neighbours=30, degree=4, n_iterations=8),
        "equation": lambda: equation_normals(z, *polynomial_library(3, 2)),
    }[method]()[:, 0]
    sine = np.linalg.norm(np.cross(normals, exact), axis=1)
    assert np.degrees(np.median(sine)) < tolerance


def test_least_squares_with_rank_deficient_matrices():
    A = np.random.default_rng(8).standard_normal((3, 20, 4))
    b = np.random.default_rng(9).standard_normal((3, 20, 2))
    A[1, :, 3] = A[1, :, 0]
    A[2, :, 3] = 0
    np.testing.assert_allclose(batched_least_squares(A, b), np.linalg.pinv(A) @ b, atol=1e-12)


def test_gmls_derivatives():
    p = np.random.default_rng(4).uniform(0, 1, (4000, 2))
    v = np.sin(p[:, :1]) * np.exp(p[:, 1:])
    d = gmls_derivatives(p, v)[:, 0]
    exact = np.column_stack([np.cos(p[:, 0]) * np.exp(p[:, 1]), v[:, 0]])
    assert np.abs(d - exact).max() < 1e-3


def test_example_of_the_paper():
    """The curve u = exp(x) is preserved by d/dx + u d/du (Section 5.1, C fixed)."""
    x = np.random.default_rng(5).uniform(-2, 1, (1000, 1))
    u = np.exp(x)
    u_x = gmls_derivatives(x, u, n_neighbours=10, degree=3)[:, 0]
    z = np.hstack([x, u, u_x])
    jet = JetSpace("x", "u", 1)
    fields = jet.dictionary(monomials(jet.independent + jet.dependent, 1))(z)
    _, theta = null_space(SymmetryProblem(fields, gmls_normals(z, 1, 10, 3)), rescale=False)
    truth = np.array([1, 0, 0, 0, 0, 1]) / np.sqrt(2)
    assert np.sqrt(1 - (truth @ theta[:, 0]) ** 2) < 1e-3  # 1e-4 in their Figure 2(f)


def test_derivatives_along_curves():
    x = np.sort(np.random.default_rng(7).uniform(0, 2, (3, 200)))
    u = np.sin(x) * np.array([[1], [2], [3]])
    exact = np.cos(x) * np.array([[1], [2], [3]])
    central = derivatives_along_curves(x, u)
    np.testing.assert_allclose(central[1], np.gradient(u[1], x[1], edge_order=2), atol=1e-9)
    assert np.abs(derivatives_along_curves(x, u, 7, 6) - exact).max() < 1e-6


def test_scattered_derivatives():
    p = np.random.default_rng(10).uniform(0, 1, (3000, 2))
    e, s, c = np.exp(p[:, 0]), np.sin(2 * p[:, 1]), np.cos(2 * p[:, 1])
    exact = np.column_stack([e * s, 2 * e * c, e * s, 2 * e * c, -4 * e * s])
    assert np.abs(scattered_derivatives(p, e * s) - exact).max() < 1e-4
