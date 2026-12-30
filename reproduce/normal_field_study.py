"""Normal fields of equation manifolds, local and from the spectral exterior calculus (Section 2.3).

    python reproduce/normal_field_study.py compute   # about a minute, saves results
    python reproduce/normal_field_study.py plot      # draws the figures

Four estimates of the normal are compared:

    eigenforms  normal complement of the 20 smoothest eigenforms
    projector   null space of the spectral tangent projector
    pca         local PCA, as a simple baseline
    gmls        local PCA refined with local polynomial fits

Errors are angles in degrees over the whole surface. The derivative u_x is estimated
with second-order differences along each solution.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import settings
import equation_manifolds
from lie_detector import normal_fields as normals
from lie_detector.spectral_calculus import SpectralExteriorCalculus, diffusion_maps

RESULTS = settings.RESULTS / "normal_fields.json"
FIGURES = settings.FIGURES

SYSTEMS = {
    "bernoulli": r"$u_x = 2u/x - x^2u^2$",
    "cosine": r"$u_x = u\cos x$",
}
BANDWIDTH = 0.05
N_EIGENFUNCTIONS = 100    # K
N_FRAME = 20              # M
N_FORMS = 20
N_NEIGHBOURS = 30
# Neighbours and degree. Section 2.4 uses 60 neighbours, but there the positions are random.
# On the common grid used here, 60 can lie on two or three values of x, too few for the fit.
GMLS = (100, 4)

NOISE_LEVELS = [0, 0.005, 0.01, 0.02, 0.03, 0.04]
N_NOISE_SAMPLES = 5
# Values tried by each method in the noise test.
# For each bandwidth h, the largest K: beyond it, exp(-h^2 lambda) reaches rounding error.
LARGEST_SIZE = {0.05: 300, 0.1: 200, 0.15: 100}
PROJECTOR_SIZES = [15, 30, 50, 75, 100, 150, 200, 300]
EIGENFORM_SIZES = [30, 50, 100, 200, 300]
NEIGHBOURS = [10, 20, 30, 50, 100, 200, 400]
GMLS_SETTINGS = [(k, q) for q in (2, 3, 4) for k in (30, 60, 100, 200, 400)]


# ----------------------------------------------------------------------------
# Computation
# ----------------------------------------------------------------------------

def make(system, n_curves, n_steps):
    return getattr(equation_manifolds, system)(n_curves, n_steps)


def estimate(method, points, basis=None):
    if method == "pca":
        return normals.pca_normals(points, 2, N_NEIGHBOURS)[:, 0]
    if method == "gmls":
        return normals.gmls_normals(points, 2, *GMLS)[:, 0]
    if method == "projector":
        return normals.projector_normals(basis, points)
    calculus = SpectralExteriorCalculus(basis, N_FRAME)
    return normals.eigenform_normals(calculus, points, N_FORMS)


def summary(error, edge):
    return {
        "mean": error.mean(), "median": np.median(error), "p95": np.percentile(error, 95),
        "above_10": 100 * np.mean(error > 10),
        "interior": error[~edge].mean(), "edge": error[edge].mean(),
    }


def compute_reference(system, n_curves, n_steps):
    """Every method with its default settings."""
    m = make(system, n_curves, n_steps)
    basis = diffusion_maps(m.points, N_EIGENFUNCTIONS, BANDWIDTH)
    result = {
        method: summary(normals.angle_error(estimate(method, m.points, basis), m.normals), m.edge)
        for method in ("eigenforms", "projector", "pca", "gmls")
    }
    # The estimate of the submitted thesis: two eigenforms, truncated coordinates.
    calculus = SpectralExteriorCalculus(basis, N_FRAME)
    for name, n_forms, truncated in (("two_truncated", 2, True), ("two", 2, False)):
        n = normals.eigenform_normals(calculus, m.points, n_forms, truncated=truncated)
        result[name] = summary(normals.angle_error(n, m.normals), m.edge)
    return result


def compute_convergence(system, n_side):
    """Mean errors for one sample size and every number of eigenfunctions."""
    m = make(system, n_side, n_side)
    size = n_side**2
    matched = int(4 * np.sqrt(size))
    sizes = sorted({k for k in (30, 50, 75, 100, 150, 200, 280) if k <= size // 3} | {matched})
    largest = diffusion_maps(m.points, sizes[-1], BANDWIDTH)

    def error(method, basis=None):
        return normals.angle_error(estimate(method, m.points, basis), m.normals).mean()

    spectral = {
        method: [error(method, largest.leading(k)) for k in sizes]
        for method in ("eigenforms", "projector")
    }
    return {"n": size, "sizes": sizes, "matched": matched, "pca": error("pca"), "gmls": error("gmls"),
            **spectral}


def compute_noise(system, level, sample):
    """Mean error of each method for every setting, on one noisy sample."""
    m = make(system, 40, 40)
    seed = [sample, NOISE_LEVELS.index(level)]
    points = m.points + level * np.random.default_rng(seed).standard_normal(m.points.shape)

    def error(n):
        return normals.angle_error(n, m.normals).mean()

    result = {"level": level, "pca": {}, "gmls": {}, "projector": {}, "eigenforms": {}}
    for k in NEIGHBOURS:
        result["pca"][str(k)] = error(normals.pca_normals(points, 2, k)[:, 0])
    for k, degree in GMLS_SETTINGS:
        n = normals.gmls_normals(points, 2, k, degree)[:, 0]
        result["gmls"][f"{k},{degree}"] = error(n)
    for h, largest_size in LARGEST_SIZE.items():
        largest = diffusion_maps(points, largest_size, h)
        for method, sizes in (("projector", PROJECTOR_SIZES), ("eigenforms", EIGENFORM_SIZES)):
            for k in sizes:
                if k <= largest_size:
                    n = estimate(method, points, largest.leading(k))
                    result[method][f"{h},{k}"] = error(n)
    return result


def compute():
    n_sides = [15, 22, 32, 45, 70]
    with ProcessPoolExecutor(settings.workers(4)) as pool:
        jobs = {}
        for s in SYSTEMS:
            jobs[s] = {
                "reference_600": pool.submit(compute_reference, s, 20, 30),
                "reference_2500": pool.submit(compute_reference, s, 50, 50),
                "convergence": [pool.submit(compute_convergence, s, n) for n in n_sides],
                "noise": [
                    pool.submit(compute_noise, s, level, sample)
                    for level in NOISE_LEVELS
                    for sample in range(N_NOISE_SAMPLES if level else 1)
                ],
            }
        results = {
            s: {
                name: [j.result() for j in job] if isinstance(job, list) else job.result()
                for name, job in parts.items()
            }
            for s, parts in jobs.items()
        }
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["compute"]:
        compute()
    elif sys.argv[1:] == ["plot"]:
        import normal_field_plots
        normal_field_plots.plot_all()
    else:
        sys.exit(__doc__)
