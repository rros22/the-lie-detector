"""Point clouds on the equation manifolds u_x = f(x, u) used in Section 2.3.

Each cloud consists of prolonged solutions (x, u, u_x), rescaled to the unit cube,
with the exact unit normals. The solutions are known in closed form, so the only
error in the points is that of the estimated derivative u_x.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EquationManifold:
    points: np.ndarray   # (N, 3)
    normals: np.ndarray  # (N, 3)
    edge: np.ndarray     # (N,), True for the outer tenth of the grid on each side
    origin: np.ndarray   # (3,), the jet coordinates are origin + size * points
    size: np.ndarray     # (3,)


def bernoulli(n_curves=20, n_steps=30, exact_derivative=False):
    """u_x = 2u/x - x^2 u^2, for 0.2 <= x <= 1.2 and u(0.2) between 0.2 and 1."""
    x = np.linspace(0.2, 1.2, n_steps)
    initial = np.linspace(0.2, 1.0, n_curves)[:, None]
    # With w = 1/u the equation becomes (x^2 w)' = x^4.
    constant = x[0] ** 2 / initial - x[0] ** 5 / 5
    u = x**2 / (x**5 / 5 + constant)
    return _prolong(
        x, u, exact_derivative,
        f=lambda x, u: 2 * u / x - x**2 * u**2,
        f_x=lambda x, u: -2 * u / x**2 - 2 * x * u**2,
        f_u=lambda x, u: 2 / x - 2 * x**2 * u,
    )


def cosine(n_curves=20, n_steps=30, exact_derivative=False):
    """u_x = u cos(x), for one period in x and u(0) between -1 and 1."""
    x = np.linspace(0, 2 * np.pi, n_steps)
    u = np.linspace(-1, 1, n_curves)[:, None] * np.exp(np.sin(x))
    return _prolong(
        x, u, exact_derivative,
        f=lambda x, u: u * np.cos(x),
        f_x=lambda x, u: -u * np.sin(x),
        f_u=lambda x, u: np.cos(x),
    )


def _prolong(x, u, exact_derivative, f, f_x, f_u):
    n_curves, n_steps = u.shape
    # Second-order differences along each curve: central, one-sided at the ends.
    u_x = f(x, u) if exact_derivative else np.gradient(u, x, axis=1, edge_order=2)
    x = np.broadcast_to(x, u.shape)

    points = np.stack([x, u, u_x], axis=-1).reshape(-1, 3)
    size = np.ptp(points, axis=0)
    # The normal is the gradient of u_x - f(x, u), in the rescaled coordinates.
    gradient = np.stack([-f_x(x, u), -f_u(x, u), np.ones_like(u)], axis=-1).reshape(-1, 3)
    normals = gradient * size
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    edge = np.ones(u.shape, dtype=bool)
    a, b = max(1, n_curves // 10), max(1, n_steps // 10)
    edge[a:-a, b:-b] = False
    origin = points.min(axis=0)
    return EquationManifold((points - origin) / size, normals, edge.ravel(), origin, size)
