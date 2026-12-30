"""Data for the examples: solutions of a differential equation."""

import numpy as np

from .data import Trajectories


def bernoulli(n_curves=100, n_samples=100, seed=0):
    """Solutions of u_x = 2u/x - x^2 u^2 for 0.2 < x < 1.2, each at its own random x."""
    x = np.sort(np.random.default_rng(seed).uniform(0.2, 1.2, (n_curves, n_samples)))
    start = np.linspace(0.2, 1, n_curves)[:, None]
    u = x**2 / (x**5 / 5 + 0.2**2 / start - 0.2**5 / 5)
    return Trajectories.from_grid(x, u[:, :, None], names=("x", "u"))
