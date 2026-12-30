"""Learned symmetries of the heat equation and of Burgers' equation.

    export OPENBLAS_NUM_THREADS=1                          # one thread per process
    python reproduce/pde_symmetry_study.py compute    # saves the results
    python reproduce/pde_symmetry_study.py compute burgers     # of one equation only
    python reproduce/pde_symmetry_study.py plot       # draws the figures

The heat equation is the example of Section 5.4 of Kreider, Harlim and Huang
(arXiv:2511.09779). There are two kinds of data:

    single  one solution, as in the paper, but at scattered points. It is a surface in
            jet space, and the fields tangent to it are the symmetries of that solution.
            On a grid, the nearest neighbours may lie on too few rows or columns to
            determine the local polynomials.
    family  many solutions, each at its own random points. They fill the equation
            manifold, and the fields tangent to it are the symmetries of the equation.

The equation manifold of the heat equation is a hyperplane. That of Burgers' equation,
u_t + u u_x = nu u_xx, is curved, and needs more solutions with fewer points on each.
All its solutions are exact, and come from the heat equation by the Cole-Hopf
transformation. Normals are named as in ode_symmetry_study.py, and errors are measured in
the same way.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sympy as sp

import settings
from lie_detector.derivatives import scattered_derivatives
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals, pca_normals
from lie_detector.null_space import field_angle, null_space
from lie_detector.symmetries import SymmetryProblem

RESULTS = settings.RESULTS / "pde_symmetries.json"
T, X, U = sp.symbols("t x u")
NU = sp.Rational(1, 10)                                  # viscosity in Burgers' equation
JETS = {"heat": JetSpace("t x", "u", 2), "burgers": JetSpace("t x", "u", 2)}
SOLUTION = {"heat": sp.exp(-X**2 / (4 * T)) / sp.sqrt(4 * sp.pi * T),
            "burgers": (1 - sp.tanh((X - T / 2) / (4 * NU))) / 2}         # travelling shock
SQUARE = {"heat": (1, 2), "burgers": (-0.5, 0.5)}        # of the single solution, in t and x
# Symmetries for polynomial dictionaries of each degree.
N_SINGLE = {"heat": {1: 1}, "burgers": {1: 4}}
N_FAMILY = {"heat": {1: 6, 2: 8, 3: 10}, "burgers": {1: 4, 2: 5, 3: 5}}

SIDES = [20, 28, 40, 56, 80, 113, 160]                   # the paper starts at 56
GMLS = {"n_neighbours": 40, "degree": 4}                 # settings of the paper for heat
N_SAMPLES = 10
FIELDS = {(e, d): JETS[e].dictionary(monomials([T, X, U], d))
          for e in N_FAMILY for d in N_FAMILY[e]}


def jet_of(equation, solution, constants=()):
    """The derivatives of a solution, and their gradients in (t, x)."""
    jet = JETS[equation]
    components = [T, X] + [
        sp.diff(solution, *J) if J else solution
        for r in range(jet.order + 1) for J in jet._multi_indices(r)
    ]
    tangents = [[sp.diff(c, v) for c in components] for v in (T, X)]
    return tuple(sp.lambdify([T, X, *constants], e, "numpy", cse=True)
                 for e in (components, tangents))


def stack(rows, n):
    return np.stack([np.broadcast_to(np.asarray(r, float), n) for r in rows], axis=-1)


class Data:
    dimension: int
    n_symmetries: dict

    def finish(self, equation, exact, normals, derivatives, parameters):
        """``parameters`` splits the points by solution, to estimate the derivatives."""
        self.equation, self.exact = equation, exact
        self.points = exact.copy()
        if derivatives == "estimated":
            for rows in parameters:
                self.points[rows, 3:] = scattered_derivatives(
                    exact[rows, :2], exact[rows, 2], JETS[equation].order)
        self.size = np.ptp(exact, axis=0)
        self.exact_normals = np.linalg.svd(normals * self.size, full_matrices=False)[2]

    def normals(self, method):
        cube = self.points / self.size
        if method == "exact":
            return self.exact_normals
        if method == "pca":
            return pca_normals(cube, self.dimension, self.pca_neighbours)
        return gmls_normals(cube, self.dimension, **self.gmls)

    def learn(self, normals, degree=1):
        """Error of the learned symmetries, with all the singular values."""
        r = self.n_symmetries[degree]
        fields = FIELDS[self.equation, degree]
        reference = fields(self.exact) / self.size[:, None]
        exact = null_space(SymmetryProblem(reference, self.exact_normals))[1][:, :r]
        sigma, theta = null_space(
            SymmetryProblem(fields(self.points) / self.size[:, None], normals))
        return field_angle(theta[:, :r], exact, reference[:, :3]), sigma, theta


class Single(Data):
    dimension = 2
    pca_neighbours = 30

    def __init__(self, equation, side, seed, derivatives="estimated", grid=False):
        rng = np.random.default_rng(seed)
        t, x = rng.uniform(*SQUARE[equation], (2, side**2))
        if grid:  # random positions of the rows and columns, as in the paper
            rows = rng.uniform(*SQUARE[equation], (2, side))
            t, x = (v.ravel() for v in np.meshgrid(*rows, indexing="ij"))
        jet, tangents = jet_of(equation, SOLUTION[equation])
        tangent = np.stack([stack(row, len(t)) for row in tangents(t, x)], axis=1)
        exact = stack(jet(t, x), len(t))
        size = np.ptp(exact, axis=0)
        normals = np.linalg.svd(tangent / size)[2][:, 2:] / size
        self.gmls, self.n_symmetries = GMLS, N_SINGLE[equation]
        self.finish(equation, exact, normals, derivatives, [slice(None)])


def equation_normals(equation, points):
    """Gradient of the equation in jet space, (N, 1, D)."""
    column = JETS[equation].names.index
    normals = np.zeros((len(points), 1, points.shape[1]))
    normals[:, 0, column("u_t")] = 1
    if equation == "heat":
        normals[:, 0, column("u_xx")] = -1
    else:
        normals[:, 0, column("u")] = points[:, column("u_x")]
        normals[:, 0, column("u_x")] = points[:, column("u")]
        normals[:, 0, column("u_xx")] = -float(NU)
    return normals


A, K, C, B = sp.symbols("a:3"), sp.symbols("k:3"), sp.symbols("c:3"), sp.symbols("b:2")
MODES = sum(a * sp.exp(-k**2 * T) * sp.sin(k * X + c) for a, k, c in zip(A, K, C))


class HeatFamily(Data):
    """Three decaying modes and an affine function of x, for t and x in [0, 1]."""

    dimension, n_symmetries = 7, N_FAMILY["heat"]
    n_solutions, n_points = 100, 200
    pca_neighbours = 300  # the manifold is flat, so that large neighbourhoods are best
    gmls = {"n_neighbours": 200, "degree": 2}

    def __init__(self, seed, derivatives="estimated"):
        rng = np.random.default_rng(seed)
        n_solutions, n_points = self.n_solutions, self.n_points
        jet = jet_of("heat", MODES + B[0] + B[1] * X, (*A, *K, *C, *B))[0]
        constants = np.vstack([
            rng.uniform(-1, 1, (3, n_solutions)), rng.uniform(0.5, 2.5, (3, n_solutions)),
            rng.uniform(0, 2 * np.pi, (3, n_solutions)), rng.uniform(-1, 1, (2, n_solutions)),
        ])
        n = n_solutions * n_points
        exact = stack(jet(*rng.uniform(0, 1, (2, n)), *np.repeat(constants, n_points, 1)), n)
        self.finish("heat", exact, equation_normals("heat", exact), derivatives,
                    np.arange(n).reshape(n_solutions, n_points))


class BurgersFamily(Data):
    """u = b - 2 nu phi_x / phi, with phi = 1 + three decaying modes, moving at speed b.

    Each solution is observed at 400 points of [0, 1]^2, from which the derivatives are
    estimated. Only ten of them are kept, away from the boundary.
    """

    dimension, n_symmetries = 7, N_FAMILY["burgers"]
    n_solutions, n_points, n_observed, margin = 2000, 10, 400, 0.15
    pca_neighbours = 30
    gmls = {"n_neighbours": 100, "degree": 2}

    def __init__(self, seed, derivatives="estimated"):
        rng = np.random.default_rng(seed)
        phi = 1 + MODES.subs(T, NU * T)
        solution = (B[0] - 2 * NU * sp.diff(phi, X) / phi).subs(X, X - B[0] * T)
        constants = (*A, *K, *C, B[0])
        jet = jet_of("burgers", solution, constants)[0]
        u = sp.lambdify([T, X, *constants], solution, "numpy")
        n = self.n_solutions
        values = np.vstack([  # the amplitudes add up to less than one, so that phi > 0
            rng.uniform(-0.3, 0.3, (3, n)), rng.uniform(0.5, 5, (3, n)),
            rng.uniform(0, 2 * np.pi, (3, n)), rng.uniform(-0.25, 0.25, (1, n)),
        ]).T
        exact, points = [], []
        for v in values:
            tx = rng.uniform(0, 1, (self.n_observed, 2))
            inside = (np.abs(tx - 0.5) < 0.5 - self.margin).all(axis=1)
            kept = np.flatnonzero(inside)[:self.n_points]
            exact.append(stack(jet(*tx[kept].T, *v), len(kept)))
            points.append(exact[-1].copy())
            if derivatives == "estimated":
                points[-1][:, 3:] = scattered_derivatives(tx, u(*tx.T, *v), at=kept)
        exact = np.concatenate(exact)
        self.finish("burgers", exact, equation_normals("burgers", exact), "exact", None)
        self.points = np.concatenate(points)


FAMILIES = {"heat": HeatFamily, "burgers": BurgersFamily}


# ----------------------------------------------------------------------------
# Experiments. Each returns a list of records for one random sample.
# ----------------------------------------------------------------------------

def single(equation, seed):
    records = []
    for side in SIDES:
        for derivatives, grid in (("exact", False), ("estimated", False), ("exact", True)):
            data = Single(equation, side, seed, derivatives, grid)
            for method in ("pca", "gmls"):
                error, sigma, _ = data.learn(data.normals(method))
                records.append({"n": side**2, "derivatives": derivatives, "grid": grid,
                                "normals": method, "error": error, "sigma": sigma.tolist()})
    return records


def family(equation, seed):
    records = []
    for derivatives in ("exact", "estimated"):
        data = FAMILIES[equation](seed, derivatives)
        for method in ("exact", "pca", "gmls"):
            normals = data.normals(method)
            for degree in N_FAMILY[equation]:
                error, sigma, _ = data.learn(normals, degree)
                records.append({"degree": degree, "derivatives": derivatives,
                                "normals": method, "error": error, "sigma": sigma.tolist()})
    return records


EXPERIMENTS = [single, family]


def merge(samples):
    merged = []
    for records in zip(*samples):
        record = dict(records[0])
        for key in ("error", "sigma"):
            record[key] = [r[key] for r in records]
        merged.append(record)
    return merged


def compute(equations):
    RESULTS.parent.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    with ProcessPoolExecutor(settings.workers(8)) as pool:
        jobs = {(f.__name__, e): [pool.submit(f, e, seed) for seed in range(N_SAMPLES)]
                for f in EXPERIMENTS for e in equations}
        for (name, e), samples in jobs.items():
            results.setdefault(name, {})[e] = merge([j.result() for j in samples])
    RESULTS.write_text(json.dumps({n: {e: r[e] for e in JETS if e in r}
                                   for n, r in results.items()}))


if __name__ == "__main__":
    if sys.argv[1:2] == ["compute"] and set(sys.argv[2:]) <= set(JETS):
        compute(sys.argv[2:] or list(JETS))
    elif sys.argv[1:] == ["plot"]:
        import pde_symmetry_plots
        pde_symmetry_plots.plot_all()
    else:
        sys.exit(__doc__)
