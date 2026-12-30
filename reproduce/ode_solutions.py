"""Prolonged solutions (x, u, u_x) of the two ODEs used in Section 2.4."""

from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

X, U = sp.symbols("x u")

EQUATIONS = {
    # u_x = numerator / denominator, invariant under rotations of the (x, u) plane.
    "rotational": (U**3 + X**2 * U - U - X) / (X * U**2 + X**3 + U - X),
    # Invariant under (x, u) -> (a x, u / a^3).
    "bernoulli": 2 * U / X - X**2 * U**2,
}
KNOWN_SYMMETRY = {  # (xi, eta)
    "rotational": (-U, X),
    "bernoulli": (X, -3 * U),
}
RANGES = {  # of x, and of the initial value of u
    "rotational": ((1, 7), (0.75, 2)),
    "bernoulli": ((0.2, 1.2), (0.2, 1)),
}


@dataclass(frozen=True)
class Solutions:
    x: np.ndarray    # (n_curves, n_steps)
    u: np.ndarray    # (n_curves, n_steps)
    u_x: np.ndarray  # exact derivative, (n_curves, n_steps)
    gradient: np.ndarray  # exact gradient of u_x - f(x, u) at each point, (N, 3)

    @property
    def points(self):
        return np.column_stack([self.x.ravel(), self.u.ravel(), self.u_x.ravel()])


def right_hand_side(system):
    return sp.lambdify([X, U], EQUATIONS[system], "numpy")


def solve(system, n_curves, n_steps, seed=None, span=None):
    """Sample a family of solutions, with evenly spaced initial values.

    With a ``seed``, each solution is observed at its own random positions x. Otherwise
    all of them share an even grid. Where the solutions are close together, the nearest
    neighbours of a point on a grid may all belong to the same curve, and do not
    determine a tangent plane.
    """
    f = right_hand_side(system)
    default_span, initial = RANGES[system]
    span = span or default_span
    # All the curves are integrated together, as one system.
    solution = solve_ivp(f, span, np.linspace(*initial, n_curves), dense_output=True,
                         method="DOP853", rtol=3e-14, atol=1e-15).sol
    if seed is None:
        x = np.tile(np.linspace(*span, n_steps), (n_curves, 1))
    else:
        x = np.sort(np.random.default_rng(seed).uniform(*span, (n_curves, n_steps)))
    u = np.stack([solution(row)[c] for c, row in enumerate(x)])
    u = refine(system, x, u, span[0], np.linspace(*initial, n_curves)[:, None])
    return Solutions(x, u, f(x, u), exact_gradient(system, x.ravel(), u.ravel()))


def integrate(system, n_curves, n_steps, seed, method, rtol, atol):
    """The same samples as ``solve``, as they come out of the integrator."""
    exact = solve(system, n_curves, n_steps, seed)
    f, (span, initial) = right_hand_side(system), RANGES[system]
    u = np.stack([
        solve_ivp(f, span, [u_0], t_eval=x, method=method, rtol=rtol, atol=atol).y[0]
        for u_0, x in zip(np.linspace(*initial, n_curves), exact.x)
    ])
    gradient = exact_gradient(system, exact.x.ravel(), u.ravel())
    return Solutions(exact.x, u, f(exact.x, u), gradient)


def refine(system, x, u, x_0, u_0):
    """Remove the error of the integrator, using the exact solution."""
    if system == "bernoulli":  # 1/u = x^3 / 5 + C / x^2
        return x**2 / (x**5 / 5 + x_0**2 / u_0 - x_0**5 / 5)

    # In polar coordinates, (1 - 1/r^2) exp(2 phi) is constant along solutions.
    def invariant(x, u):
        return (1 - 1 / (x**2 + u**2)) * np.exp(2 * np.arctan2(u, x))

    constant = invariant(x_0, u_0)
    for _ in range(3):  # Newton's method for u, at each x
        r2 = x**2 + u**2
        slope = np.exp(2 * np.arctan2(u, x)) * (2 * u / r2**2 + (1 - 1 / r2) * 2 * x / r2)
        u = u - (invariant(x, u) - constant) / slope
    return u


def exact_gradient(system, x, u):
    f = EQUATIONS[system]
    f_x, f_u = (sp.lambdify([X, U], sp.diff(f, v), "numpy")(x, u) for v in (X, U))
    return np.column_stack([-f_x, -f_u, np.ones_like(x)])
