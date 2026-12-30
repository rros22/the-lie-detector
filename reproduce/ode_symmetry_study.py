"""Learned symmetries of the two ODEs of Section 2.4, for several estimates of the normal.

    python reproduce/ode_symmetry_study.py compute   # saves the results
    python reproduce/ode_symmetry_study.py compute integration   # only this experiment
    python reproduce/ode_symmetry_study.py plot      # draws the figures

Normals:

    exact  gradient of the equation
    pca    local PCA
    gmls   local polynomial fit (Kreider, Harlim and Huang, arXiv:2511.09779)

Points, fields and normals are rescaled so that the data fill the unit cube. The error is
the angle between the learned fields and the exact ones, as vector fields in the (x, u)
plane over the data. If the dictionary contains several symmetries it is the largest angle
between the two spaces. Each solution is sampled at its own random positions.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest

import numpy as np
import sympy as sp

import settings
from ode_solutions import EQUATIONS, U, X, integrate, solve
from lie_detector.derivatives import derivatives_along_curves, gmls_derivatives
from lie_detector.jets import JetSpace, monomials
from lie_detector.normal_fields import gmls_normals, pca_normals
from lie_detector.null_space import field_angle, null_space
from lie_detector.symmetries import SymmetryProblem

RESULTS = settings.RESULTS / "ode_symmetries.json"
JET = JetSpace("x", "u", 1)
DICTIONARIES = {
    "thesis": [1 / X, 1 / U, 1 / X**2, 1 / U**2, X, U, sp.Integer(1)],
    **{str(degree): monomials([X, U], degree) for degree in range(1, 6)},
}
# Number of exact symmetries in each dictionary.
N_SYMMETRIES = {
    "rotational": {"thesis": 1, "1": 1, "2": 1, "3": 2, "4": 4, "5": 7},
    "bernoulli": {"thesis": 1, "1": 1, "2": 1, "3": 1, "4": 1, "5": 2},
}

N_SAMPLES = 6
SIDE = 100                                      # curves, and points on each curve
SIDES = [24, 40, 70, 120, 200]
PCA_SIDES = [24, 40, 70, 120, 200, 350, 600]
N_LARGE_SAMPLES = 3                             # samples with the larger PCA_SIDES
PCA_NEIGHBOURS = 30
GMLS = {"n_neighbours": 60, "degree": 4}
NOISE_LEVELS = [0, 0.0003, 0.001, 0.003, 0.01, 0.03]
# Settings tried by each method in the noise test.
NOISE_PCA = [30, 100, 300]
NOISE_GMLS = [(200, 2), (200, 3), (60, 4), (300, 4)]

# Integrators, with their relative and absolute tolerances. The last one is SciPy's default.
INTEGRATORS = [("DOP853", 3e-14, 1e-15), ("DOP853", 1e-10, 1e-12), ("DOP853", 1e-6, 1e-9),
               ("RK45", 1e-10, 1e-12), ("RK45", 1e-6, 1e-9), ("RK45", 1e-3, 1e-6)]


class Data:
    """Samples of the solutions, with any estimate of the derivative and noise."""

    def __init__(self, system, side, seed, derivative="exact", noise=0.0,
                 integrator=None):
        self.system = system
        solutions = (integrate(system, side, side, seed, *integrator) if integrator
                     else solve(system, side, side, seed=seed))
        self.exact = solutions.points
        self.size = np.ptp(self.exact, axis=0)
        self.points = self.exact.copy()
        if derivative != "exact":
            self.points[:, 2] = estimate_derivative(derivative, solutions)
        rng = np.random.default_rng([seed, round(1e5 * noise)])
        self.points += noise * self.size * rng.standard_normal(self.points.shape)
        normals = solutions.gradient * self.size
        self.exact_normals = (normals / np.linalg.norm(normals, axis=1, keepdims=True))[:, None]

    def normals(self, method, **settings):
        cube = self.points / self.size
        if method == "exact":
            return self.exact_normals
        if method == "pca":
            return pca_normals(cube, 2, settings.get("n_neighbours", PCA_NEIGHBOURS))
        return gmls_normals(cube, 2, **(settings or GMLS))

    def normal_error(self, normals):
        cosine = np.abs(np.sum(normals * self.exact_normals, axis=(1, 2)))
        return np.degrees(np.arccos(np.clip(cosine, 0, 1))).mean()

    def fields(self, dictionary, exact=False):
        points = self.exact if exact else self.points
        return FIELDS[dictionary](points) / self.size[:, None]

    def learn(self, normals, dictionary, rescale=True):
        """Error of the learned symmetries, with the lowest singular values."""
        r = N_SYMMETRIES[self.system][dictionary]
        reference = self.fields(dictionary, exact=True)
        exact = null_space(SymmetryProblem(reference, self.exact_normals))[1][:, :r]
        problem = SymmetryProblem(self.fields(dictionary), normals)
        sigma, theta = null_space(problem, rescale=rescale)
        return field_angle(theta[:, :r], exact, reference[:, :2]), sigma[:r + 2].tolist()


FIELDS = {name: JET.dictionary(functions) for name, functions in DICTIONARIES.items()}


def estimate_derivative(method, solutions):
    x, u = solutions.x, solutions.u
    if method == "central":
        return derivatives_along_curves(x, u).ravel()
    if method == "polynomial":
        return derivatives_along_curves(x, u, window=9, degree=6).ravel()
    # GMLS needs to know which solution each point belongs to.
    curve = np.repeat(np.linspace(0, 1, len(x)), x.shape[1])
    parameters = np.column_stack([x.ravel(), curve])
    return gmls_derivatives(parameters, u.reshape(-1, 1), **GMLS)[:, 0, 0]


# ----------------------------------------------------------------------------
# Experiments. Each returns a list of records for one random sample.
# ----------------------------------------------------------------------------

def steps(system, seed):
    """Which step of the method the error comes from."""
    records = []
    for derivative in ("exact", "central", "polynomial", "gmls"):
        data = Data(system, SIDE, seed, derivative)
        for method in ("exact", "pca", "gmls"):
            normals = data.normals(method)
            error, _ = data.learn(normals, "thesis")
            records.append({"derivative": derivative, "normals": method, "error": error,
                            "normal_error": data.normal_error(normals)})
    return records


def formulations(system, seed):
    """The null space problem, with and without rescaling."""
    data = Data(system, SIDE, seed, "polynomial")
    return [
        {"normals": method, "dictionary": dictionary, "formulation": f,
         "error": data.learn(normals, dictionary, f == "linear")[0]}
        for method in ("pca", "gmls") for normals in [data.normals(method)]
        for dictionary in ("thesis", "1", "2") for f in ("unscaled", "linear")
    ]


def convergence(system, seed):
    records = []
    for side in SIDES:
        data = Data(system, side, seed, "polynomial")
        for method in ("pca", "gmls"):
            normals = data.normals(method)
            for dictionary in ("thesis", "1"):
                records.append({"n": side**2, "normals": method, "dictionary": dictionary,
                                "error": data.learn(normals, dictionary)[0],
                                "normal_error": data.normal_error(normals)})
    return records


def pca_convergence(system, seed):
    """Local PCA with up to 360,000 points, and exact derivatives."""
    records = []
    for side in PCA_SIDES:
        if side > max(SIDES) and seed >= N_LARGE_SAMPLES:
            continue
        data = Data(system, side, seed)
        normals = data.normals("pca")
        for dictionary in ("1", "thesis", "2"):
            records.append({"n": side**2, "dictionary": dictionary,
                            "error": data.learn(normals, dictionary)[0],
                            "normal_error": data.normal_error(normals)})
    return records


def basis(system, seed):
    data = Data(system, 120, seed, "polynomial")
    records = []
    for method in ("exact", "pca", "gmls"):
        normals = data.normals(method)
        for dictionary in DICTIONARIES:
            error, sigma = data.learn(normals, dictionary)
            records.append({"normals": method, "dictionary": dictionary, "error": error,
                            "sigma": sigma, "normal_error": data.normal_error(normals)})
    return records


def noise(system, seed):
    records = []
    for level in NOISE_LEVELS:
        data = Data(system, SIDE, seed, noise=level)
        settings = [("pca", {"n_neighbours": k}) for k in NOISE_PCA]
        settings += [("gmls", {"n_neighbours": k, "degree": q}) for k, q in NOISE_GMLS]
        for method, chosen in settings:
            normals = data.normals(method, **chosen)
            for dictionary in ("1", "2"):
                records.append({"level": level, "normals": method, "settings": str(chosen),
                                "dictionary": dictionary,
                                "error": data.learn(normals, dictionary)[0]})
    return records


def integration(system, seed):
    """Trajectories from an integrator, instead of exact ones."""
    exact = Data(system, SIDE, seed).points[:, 1]
    records = []
    for integrator in [None, *INTEGRATORS]:
        for derivative in ("exact", "polynomial"):
            data = Data(system, SIDE, seed, derivative, integrator=integrator)
            trajectory = np.abs(data.points[:, 1] - exact).max() / np.ptp(exact)
            for method in ("pca", "gmls"):
                records.append({"integrator": integrator, "derivative": derivative,
                                "normals": method, "trajectory_error": trajectory,
                                "error": data.learn(data.normals(method), "thesis")[0]})
    return records


EXPERIMENTS = [steps, formulations, convergence, basis, noise, integration, pca_convergence]


def merge(samples):
    """Collect the errors of all the samples, which have the same settings."""
    merged = []
    for records in zip_longest(*samples):
        records = [r for r in records if r is not None]
        record = dict(records[0])
        for key in ("error", "normal_error", "trajectory_error", "sigma"):
            if key in record:
                record[key] = [r[key] for r in records]
        merged.append(record)
    return merged


def compute(names):
    """Run the named experiments, or all of them, and keep the other results."""
    RESULTS.parent.mkdir(exist_ok=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for experiment in EXPERIMENTS:
        if names and experiment.__name__ not in names:
            continue
        # The largest samples need about 2 GB each.
        workers = 2 if experiment is pca_convergence else 5
        with ProcessPoolExecutor(settings.workers(workers)) as pool:
            jobs = {
                s: [pool.submit(experiment, s, seed) for seed in range(N_SAMPLES)]
                for s in EQUATIONS
            }
            results[experiment.__name__] = {
                s: merge([job.result() for job in runs]) for s, runs in jobs.items()
            }
        RESULTS.write_text(json.dumps(results))
        print("saved", experiment.__name__, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compute"]:
        compute(sys.argv[2:])
    elif sys.argv[1:] == ["plot"]:
        import ode_symmetry_plots
        ode_symmetry_plots.plot_all()
    else:
        sys.exit(__doc__)
