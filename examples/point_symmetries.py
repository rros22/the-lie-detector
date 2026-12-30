"""Point symmetries: the scaling symmetry of a Bernoulli equation.

    python examples/point_symmetries.py

The data are solutions of u_x = 2u/x - x^2 u^2. The method does not know the equation. Among
the fields whose components are polynomials of degree 1 in (x, u), there is one symmetry,

    X = x d/dx - 3u d/du.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lie_detector import datasets
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals
from lie_detector.null_space import echelon, formula, null_space
from lie_detector.symmetries import SymmetryProblem

OUTPUT = Path(__file__).parent / "output"


def main():
    # 1. Lift the solutions to jet space, and divide each coordinate by its range.
    data = datasets.bernoulli(n_curves=100, n_samples=100)
    jets = np.column_stack([data.x, data.u, data.derivative()])
    size = np.ptp(jets, axis=0)

    # 2. Estimate the normals of the surface that they form.
    normals = gmls_normals(jets / size, dimension=2, n_neighbours=30)

    # 3. Find the prolonged fields of the dictionary which are tangent to it.
    space = JetSpace("x", "u", order=1)
    dictionary = space.dictionary(monomials(space.independent + space.dependent, degree=1))
    fields = dictionary(jets) / size[:, None]
    sigma, theta = null_space(SymmetryProblem(fields, normals))

    print("Singular values:", " ".join(f"{s:.1e}" for s in sigma))
    symmetry = echelon(theta[:, :1])[:, 0]
    print("Learned symmetry:", formula(symmetry, dictionary.labels))

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    left.semilogy(np.arange(1, len(sigma) + 1), sigma, "o")
    left.set(xlabel="Index", ylabel="Singular value")
    for x, u in list(zip(data.split(data.x), data.split(data.u)))[::8]:
        right.plot(x, u, color="0.8")
    shown = np.random.default_rng(0).choice(len(jets), 150, replace=False)
    arrows = np.einsum("nDk,k->nD", dictionary(jets[shown]), symmetry)
    right.quiver(*jets[shown, :2].T, *arrows[:, :2].T, angles="xy", color="tab:purple")
    right.set(xlabel="$x$", ylabel="$u$", title="Learned symmetry, over the solutions")
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / "point_symmetries.png", dpi=150)


if __name__ == "__main__":
    main()
