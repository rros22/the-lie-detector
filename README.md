# The Lie detector

Finds the symmetries of a differential equation from samples of its solutions. The equation
itself is not needed.

A symmetry takes solutions to other solutions. In the space of the variables and the
derivatives, the solutions form a manifold, and the symmetries are the vector fields that are
tangent to it. The method has three steps:

1. Estimate the normals of the manifold at each data point.
2. Write the unknown field in a dictionary of functions, and prolong it to the derivatives.
3. Find the combinations which are orthogonal to the normals: the null space of a matrix.

![Learned symmetries of two equations](docs/symmetries.png)

*Two equations. To the left, the singular values of the matrix: a small one is a symmetry. To
the right, the learned field over some of the solutions. The first is a rotation, and the
second is the scaling x d/dx - 3u d/du.*

This is the code of Chapter 2 of the PhD thesis of Ramon Ros. The name is only a pun on Sophus
Lie: the repository has no relation to the paper *The Lie Detector* of Young and Lawrie
([arXiv:2001.01285](https://arxiv.org/abs/2001.01285)).

## Install

Python 3.10 or later:

    git clone https://github.com/rros22/the-lie-detector
    cd the-lie-detector
    python3 -m venv .venv
    source .venv/bin/activate            # on Windows: .venv\Scripts\activate
    pip install -e ".[examples,test]"

## First example

    $ python examples/point_symmetries.py
    Singular values: 7.3e-06 2.0e-01 3.5e-01 4.6e-01 8.8e-01 9.8e-01
    Learned symmetry: - 0.3333 x d/dx + u d/du

The data are solutions of `u_x = 2u/x - x^2 u^2`. There is one small singular value, so there is
one symmetry. It is the known one, `x d/dx - 3u d/du`, divided by -3.

| Example | What it does |
|---|---|
| `point_symmetries.py` | The one above, in fifty lines |
| `normal_fields.py` | Compares four estimates of the normals of a surface with the exact ones |
| `your_own_data.py` | Finds the symmetries of the data in a CSV file |

They take a few seconds. The first two save a figure in `examples/output`.

## Your own data

### 1. Write the solutions to a CSV file

One row for each sample, with a header:

    solution,t,q,p
    0,0.03,0.51,-0.22
    0,0.15,0.48,-0.28
    1,0.07,-0.90,0.13

- **First column:** which solution the sample belongs to. Any label will do.
- **Second column:** the independent variable.
- **The rest:** the dependent variables. The names in the header appear in the formulas.

The rows can be in any order, and the solutions can have different lengths. Derivatives are
estimated from the data. An equation of second order has to be written as a system of first
order, with the velocity as another variable.

One solution is not enough. The method needs a family of them, with different initial
conditions, that covers a region of the space of the variables. In our examples there are about
100, with 10 to 100 samples each.

### 2. Run the script

    $ python examples/your_own_data.py examples/data/bernoulli.csv
    3000 samples of 100 solutions, variables x, u
    Singular values: 1.6e-03 2.0e-01 3.5e-01 4.7e-01 8.8e-01 9.8e-01
    Using the first 1: the next one is 124.3 times larger.
      X = - 0.3333 x d/dx + u d/du

The number of symmetries is read from the gap between the small singular values and the rest. If
there are several, any combination of them is a symmetry too, and the script prints a simple
basis.

### 3. If it does not work

| Problem | Try |
|---|---|
| Noisy data | `--window 15 --window-degree 4`, or wider. The derivatives are the most sensitive step |
| No small singular value | A larger `--degree`. The symmetry may not be in the dictionary |
| Many small singular values | A smaller `--degree`, or more solutions. The data may not cover the manifold |
| Long formulas that change with `--degree` | They are approximations, not symmetries. Use a smaller degree |
| "fewer samples than the window" | A smaller `--window` and `--window-degree` |

`--help` lists all the options.

### From Python

```python
import numpy as np
from lie_detector import Trajectories
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals
from lie_detector.null_space import echelon, formula, null_space
from lie_detector.symmetries import SymmetryProblem

data = Trajectories.from_csv("examples/data/bernoulli.csv")
# or Trajectories.from_arrays(solution, x, u), with u of shape (N, m)

jets = np.column_stack([data.x, data.u, data.derivative()])      # (N, D)
size = np.ptp(jets, axis=0)
normals = gmls_normals(jets / size, dimension=2, n_neighbours=60)

space = JetSpace("x", "u", order=1)
dictionary = space.dictionary(monomials(space.independent + space.dependent, degree=1))
sigma, theta = null_space(SymmetryProblem(dictionary(jets) / size[:, None], normals))
print(formula(echelon(theta[:, :1])[:, 0], dictionary.labels))
```

The dimension is that of the manifold: the number of independent variables plus that of the
constants of integration. For a system of `m` first order ODEs it is `m + 1`.

**Partial differential equations** work in the same way, but there is no script, because the
layout of the data varies more. Estimate the derivatives with
`lie_detector.derivatives.scattered_derivatives`, build the fields with
`JetSpace("t x", "u", order=2)`, and continue as above. See `reproduce/pde_symmetry_study.py`.

## Reproduce the thesis

    python reproduce/run.py figures      # Figures 2.10 to 2.28 and D.1, from the saved results
    python reproduce/run.py tables       # the tables
    python reproduce/run.py compute      # repeats all the computations (about 25 minutes, and longer with LAMMPS)

One of the examples is an atom that moves inside a tube of fixed atoms, simulated with LAMMPS. The
force is a sum over hundreds of atoms, and its symmetries are only approximate. The input is
`reproduce/tube.in`. LAMMPS is only needed to repeat the simulations, not for the figures.

[reproduce/README.md](reproduce/README.md) says which script makes each figure and table.

## How the code is organised

    src/lie_detector/
        normal_fields/          local.py (PCA, GMLS, fitted equation), spectral.py
        symmetries.py           the linear problem for the symmetries
        jets.py                 jet spaces and prolongation of vector fields
        null_space.py           its solution, and how it is printed
        data.py                 samples of solutions, from arrays or CSV
        derivatives.py          derivatives from samples
        datasets.py             data for the examples
        spectral_calculus/      a copy of spectral-exterior-calculus, see below
    examples/
    reproduce/                  figures and tables of the thesis
    tests/                      python -m pytest, a few seconds

Arrays have one sample per row: `N` samples, `m` dependent variables, `K` functions, `D`
coordinates in jet space.

## Limitations

- The results depend on the accuracy of the derivatives, and noise of 1% can be enough to hide a
  symmetry.
- The number of symmetries is only clear if there is a gap in the singular values.
- A symmetry that is not in the dictionary cannot be found.
- The spectral estimates of the normals are limited to surfaces with one normal at each point.

## Sources

- T. Berry and D. Giannakis, *Spectral exterior calculus*,
  [arXiv:1802.01209](https://arxiv.org/abs/1802.01209). The folder `spectral_calculus` is my
  implementation of their method, copied from
  [spectral-exterior-calculus](https://github.com/rros22/spectral-exterior-calculus). The two
  spectral estimates of the normals, in `normal_fields/spectral.py`, are built on it and are not
  in their paper.
- M. Kreider, J. Harlim and D. Huang, *A model-free method for discovering symmetry in
  differential equations*, [arXiv:2511.09779](https://arxiv.org/abs/2511.09779). The GMLS
  normals and the fitted equation follow this paper and the code published with it, and are
  written here from scratch.

## Citation and licence

Please cite the repository with [CITATION.cff](CITATION.cff). The code is under the
[MIT licence](LICENSE).
