"""Normal fields: four estimates of the normals of an equation manifold.

    python examples/normal_fields.py

The solutions of u_x = 2u/x - x^2 u^2, with u_x as a third coordinate, form a surface. Its
normal is the gradient of u_x - f(x, u), which we use to measure the error. The figure is
saved in examples/output.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lie_detector import datasets
from lie_detector.normal_fields import (
    angle_error, eigenform_normals, gmls_normals, pca_normals, projector_normals,
)
from lie_detector.spectral_calculus import SpectralExteriorCalculus, diffusion_maps

OUTPUT = Path(__file__).parent / "output"


def surface():
    """Points (N, 3) in the unit cube, and the exact normals."""
    data = datasets.bernoulli(n_curves=50, n_samples=40)
    x, u = data.x, data.u[:, 0]
    points = np.column_stack([x, u, data.derivative()])
    size = np.ptp(points, axis=0)
    gradient = np.column_stack([2 * u / x**2 + 2 * x * u**2, 2 * x**2 * u - 2 / x, np.ones_like(x)])
    normals = gradient * size                    # normals change with the scale of the axes
    return (points - points.min(axis=0)) / size, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def main():
    points, exact = surface()
    basis = diffusion_maps(points, n_eigenfunctions=100, bandwidth=0.05)
    calculus = SpectralExteriorCalculus(basis, n_frame=20)
    estimates = {
        "Local PCA": pca_normals(points, dimension=2, n_neighbours=20)[:, 0],
        "GMLS": gmls_normals(points, dimension=2, n_neighbours=30)[:, 0],
        "Tangent projector": projector_normals(basis, points),
        "Eigenforms": eigenform_normals(calculus, points, n_forms=20),
    }
    figure, axes = plt.subplots(1, 4, figsize=(18, 5), subplot_kw={"projection": "3d"}, layout="constrained")
    print("Angle to the exact normals, in degrees")
    for ax, (name, normals) in zip(axes, estimates.items()):
        error = angle_error(normals, exact)
        print(f"  {name:18s} median {np.median(error):8.4f}   largest {error.max():8.3f}")
        dots = ax.scatter(*points.T, c=np.log10(np.maximum(error, 1e-3)), s=6, vmin=-3, vmax=2)
        ax.set(title=name, xlabel="$x$", ylabel="$u$", zlabel="$u_x$")
        ax.locator_params(nbins=3)
        ax.view_init(22, -125)
    figure.colorbar(dots, ax=axes, shrink=0.7, label="$\\log_{10}$ of the error (degrees)")
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / "normal_fields.png", dpi=150)


if __name__ == "__main__":
    main()
