"""Learned symmetries of the Stuart-Landau oscillator, a system with two normals.

    export OPENBLAS_NUM_THREADS=1                                # one thread per process
    python reproduce/oscillator_symmetry_study.py compute   # saves the results
    python reproduce/oscillator_symmetry_study.py plot      # draws the figures

    x_t = -x (x^2 + y^2 - 1) + y,    y_t = -y (x^2 + y^2 - 1) - x.

This is the example of Section 5.2 of Kreider, Harlim and Huang (arXiv:2511.09779). The
solutions form a manifold of dimension 3 in the jet space (t, x, y, x_t, y_t), with two
normals at each point. The symmetries are the translation d/dt and the rotation
-y d/dx + x d/dy. Eliminating t gives the rotational ODE of ode_solutions.py, up to a
reflection.

Normals are named as in ode_symmetry_study.py, and errors are measured in the same way.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sympy as sp

import settings
from lie_detector.derivatives import derivatives_along_curves
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals, pca_normals
from lie_detector.null_space import field_angle, null_space
from lie_detector.symmetries import SymmetryProblem

RESULTS = settings.RESULTS / "oscillator_symmetries.json"
T, X, Y = sp.symbols("t x y")
JET = JetSpace("t", "x y", 1)
VELOCITY = [-X * (X**2 + Y**2 - 1) + Y, -Y * (X**2 + Y**2 - 1) - X]
FIELDS = {d: JET.dictionary(monomials([T, X, Y], d)) for d in (1, 2)}
N_SYMMETRIES = 2                          # for both dictionaries

RANGES = {  # of t, and of the initial radius
    "wide": ((0, 1), (0.5, 1.5)),
    "paper": ((0, np.pi), (1, 1.3)),      # Section 5.2 of the paper
}
SIZES = [(80, 10), (150, 14), (300, 20), (600, 28), (1100, 38), (1600, 50)]  # curves, points
MAIN_SIZE = SIZES[3]
N_SAMPLES = 6
PCA_NEIGHBOURS = 30
GMLS = {"n_neighbours": 80, "degree": 4}


def velocity(x, y):
    return np.stack(sp.lambdify([X, Y], VELOCITY, "numpy")(x, y), axis=-1)


def exact_normals(points, size):
    """Orthonormal normals of the two equations, in the rescaled jet space."""
    jacobian = sp.lambdify([X, Y], sp.Matrix(VELOCITY).jacobian([T, X, Y]).tolist(), "numpy")
    gradients = np.zeros((len(points), 2, 5))
    for e, row in enumerate(jacobian(points[:, 1], points[:, 2])):
        for v, value in enumerate(row):
            gradients[:, e, v] = -value
        gradients[:, e, 3 + e] = 1
    return np.linalg.svd(gradients * size, full_matrices=False)[2]


class Data:
    """Samples of random solutions, each at its own random times."""

    def __init__(self, size, seed, ranges="wide", derivative="polynomial"):
        rng = np.random.default_rng(seed)
        span, radius = RANGES[ranges]
        n_curves, n_steps = size
        r_0 = rng.uniform(*radius, (n_curves, 1))
        phase = rng.uniform(0, 2 * np.pi, (n_curves, 1))
        t = np.sort(rng.uniform(*span, (n_curves, n_steps)))
        r = 1 / np.sqrt(1 - (1 - 1 / r_0**2) * np.exp(-2 * t))  # exact solution
        x, y = r * np.cos(phase - t), r * np.sin(phase - t)
        base = np.column_stack([t.ravel(), x.ravel(), y.ravel()])
        self.exact = np.hstack([base, velocity(*base[:, 1:].T)])
        self.points = self.exact.copy()
        if derivative != "exact":
            settings = {"polynomial": (9, 6), "central": (3, 2)}[derivative]
            for column, u in ((3, x), (4, y)):
                self.points[:, column] = derivatives_along_curves(t, u, *settings).ravel()
        self.size = np.ptp(self.exact, axis=0)
        self.exact_normals = exact_normals(self.exact, self.size)

    def normals(self, method):
        cube = self.points / self.size
        if method == "exact":
            return self.exact_normals
        if method == "pca":
            return pca_normals(cube, 3, PCA_NEIGHBOURS)
        return gmls_normals(cube, 3, **GMLS)

    def fields(self, degree, exact=False):
        return FIELDS[degree](self.exact if exact else self.points) / self.size[:, None]

    def learn(self, normals, degree=1):
        """Error of the learned symmetries, singular values and coefficients."""
        reference = self.fields(degree, exact=True)
        exact = null_space(SymmetryProblem(reference, self.exact_normals))[1]
        problem = SymmetryProblem(self.fields(degree), normals)
        sigma, theta = null_space(problem)
        error = field_angle(theta[:, :N_SYMMETRIES], exact[:, :N_SYMMETRIES], reference[:, :3])
        return error, sigma, theta

    def normal_error(self, normals):
        """Mean of the largest angle between the estimated and exact normal spaces."""
        cosine = np.linalg.svd(normals @ self.exact_normals.transpose(0, 2, 1))[1][:, -1]
        return np.degrees(np.arccos(np.clip(cosine, 0, 1))).mean()


# ----------------------------------------------------------------------------
# Experiments. Each returns a list of records for one random sample.
# ----------------------------------------------------------------------------

def convergence(seed, size):
    records = []
    for ranges in RANGES:
        for derivative in ("exact", "polynomial", "central"):
            if derivative == "central" and size != MAIN_SIZE:
                continue
            data = Data(size, seed, ranges, derivative)
            for method in ("pca", "gmls"):
                normals = data.normals(method)
                for degree in FIELDS:
                    records.append({
                        "ranges": ranges, "n": size[0] * size[1], "normals": method,
                        "derivative": derivative, "degree": degree,
                        "error": data.learn(normals, degree)[0],
                        "normal_error": data.normal_error(normals)})
    return records


def choice_of_normals(seed):
    """Replace the two normals by others, or keep only one of them."""
    data = Data(MAIN_SIZE, seed)
    angle = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(data.points))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    records = []
    for method in ("exact", "pca", "gmls"):
        both = data.normals(method)
        rotated = np.einsum("abn,nbD->naD", rotation, both)
        for name, normals in (("both", both), ("rotated", rotated), ("one", rotated[:, :1])):
            error, sigma, _ = data.learn(normals)
            records.append({"normals": method, "choice": name, "error": error,
                            "sigma": sigma.tolist()})
    return records


def limit_cycle(seed):
    """A single solution, x = cos t, y = -sin t: dimension 1, with four normals.

    Its only affine symmetry is d/dt + y d/dx - x d/dy, along the solution itself.
    """
    records = []
    for n in 10 * 2 ** np.arange(3, 11):
        t = np.random.default_rng(seed).uniform(0, 2 * np.pi, n)
        c, s = np.cos(t), np.sin(t)
        points = np.column_stack([t, c, -s, -s, -c])
        exact = np.zeros(12)
        for label, value in (("1 d/dt", 1), ("y d/dx", 1), ("x d/dy", -1)):
            exact[FIELDS[1].labels.index(label)] = value
        fields = FIELDS[1](points)
        for method, normals in (("pca", pca_normals(points, 1, 10)),
                                ("gmls", gmls_normals(points, 1, 10, 3))):
            sigma, theta = null_space(SymmetryProblem(fields, normals))
            records.append({"n": int(n), "normals": method, "sigma": sigma.tolist(),
                            "error": field_angle(theta[:, :1], exact, fields[:, :3])})
    return records


def merge(samples):
    """Collect the results of all the samples, which have the same settings."""
    merged = []
    for records in zip(*samples):
        record = dict(records[0])
        for key in ("error", "normal_error", "sigma"):
            if key in record:
                record[key] = [r[key] for r in records]
        merged.append(record)
    return merged


def compute():
    RESULTS.parent.mkdir(exist_ok=True)
    seeds = range(N_SAMPLES)
    with ProcessPoolExecutor(settings.workers(4)) as pool:
        runs = {size: [pool.submit(convergence, seed, size) for seed in seeds]
                for size in reversed(SIZES)}
        results = {f.__name__: merge(list(pool.map(f, seeds)))
                   for f in (choice_of_normals, limit_cycle)}
        results["convergence"] = [
            record for size in SIZES for record in merge([r.result() for r in runs[size]])
        ]
    RESULTS.write_text(json.dumps(results))


if __name__ == "__main__":
    if sys.argv[1:] == ["compute"]:
        compute()
    elif sys.argv[1:] == ["plot"]:
        import oscillator_symmetry_plots
        oscillator_symmetry_plots.plot_all()
    else:
        sys.exit(__doc__)
