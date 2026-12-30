"""Learn the point symmetries of your own system of ODEs, from a CSV file with solutions.

    python examples/your_own_data.py examples/data/bernoulli.csv
    python examples/your_own_data.py my_data.csv --degree 2 --window 15 --window-degree 4

The file has a header and one row for each sample, with the columns

    solution, x, u1, u2, ...

The first is a label for the solution to which the sample belongs. The names in the header
are used in the formulas, and have to be valid names of variables. The derivatives u_x are
estimated, and are not needed in the file. The README explains how to choose the settings
and how to read the output.
"""

import argparse

import numpy as np

from lie_detector import Trajectories
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals
from lie_detector.null_space import echelon, formula, null_space
from lie_detector.symmetries import SymmetryProblem


def point_symmetries(data, u_x, options):
    """Fields with polynomial components, tangent to the manifold formed by the data."""
    jets = np.column_stack([data.x, data.u, u_x])
    size = np.ptp(jets, axis=0)
    normals = gmls_normals(jets / size, dimension=1 + data.u.shape[1], n_neighbours=options.neighbours)
    space = JetSpace(data.names[0], " ".join(data.names[1:]), order=1)
    dictionary = space.dictionary(monomials(space.independent + space.dependent, options.degree))
    sigma, theta = null_space(SymmetryProblem(dictionary(jets) / size[:, None], normals))
    count = choose_count(sigma, options)
    for column in echelon(theta[:, :count]).T:
        print("  X =", formula(column, dictionary.labels))


def choose_count(sigma, options):
    """The number of symmetries: that of --count, or the one before the largest gap."""
    print("Singular values:", " ".join(f"{s:.1e}" for s in sigma[:12]), "..." if len(sigma) > 12 else "")
    if options.count:
        return options.count
    first = np.maximum(sigma[:min(len(sigma), 25)], 1e-15)
    if len(first) == 1:
        return 1
    ratios = first[1:] / first[:-1]
    count = int(np.argmax(ratios)) + 1
    print(f"Using the first {count}: the next one is {ratios[count - 1]:.1f} times larger.")
    if ratios[count - 1] < 10:
        print("This gap is small, and the number of symmetries is uncertain. Choose it with --count.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("file", help="CSV file with the columns: solution, x, u1, u2, ...")
    add("--degree", type=int, default=1, help="largest degree of the polynomials (default: 1)")
    add("--count", type=int, help="number of symmetries to print (default: up to the largest gap)")
    add("--window", type=int, default=9, help="samples in each fit of the derivative (default: 9)")
    add("--window-degree", type=int, default=6, help="degree of those fits (default: 6)")
    add("--neighbours", type=int, default=60, help="points in each local fit (default: 60)")
    options = parser.parse_args()

    data = Trajectories.from_csv(options.file)
    print(f"{len(data)} samples of {len(np.unique(data.curve))} solutions, variables {', '.join(data.names)}")
    point_symmetries(data, data.derivative(options.window, options.window_degree), options)


if __name__ == "__main__":
    main()
