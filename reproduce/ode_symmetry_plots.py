"""Figures of ode_symmetry_study.py."""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

import settings
import ode_symmetry_study as study
from ode_solutions import solve
from lie_detector.null_space import null_space
from lie_detector.symmetries import SymmetryProblem

from singular_values import singular_values

FIGURES = settings.FIGURES
COLOURS = {"exact": "#191919", "pca": "#00b894", "gmls": "#7c4dcc"}
MARKERS = {"exact": "D", "pca": "^", "gmls": "o"}
LABELS = {"exact": "Exact normals", "pca": "Local PCA", "gmls": "GMLS"}
TITLES = {"rotational": "Rotational ODE", "bernoulli": "Bernoulli ODE"}

plt.rcParams.update({
    "text.usetex": settings.LATEX, "font.family": "serif", "font.serif": [settings.FONT],
    "font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 17,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.edgecolor": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": "0.9", "lines.linewidth": 2, "lines.markersize": 8,
})


def plot_all():
    results = json.loads(study.RESULTS.read_text())
    FIGURES.mkdir(exist_ok=True)
    plot_learned()
    plot_convergence(results)
    plot_basis(results)
    plot_noise(results)


def plot_learned():
    """Singular values, and the learned field over some solutions."""
    figure, axes = plt.subplots(2, 2, figsize=(14, 14), layout="constrained")
    for row, system in zip(axes, TITLES):
        data = study.Data(system, study.SIDE, seed=0, derivative="polynomial")
        series = []
        for method in ("exact", "pca", "gmls"):
            problem = SymmetryProblem(data.fields("thesis"), data.normals(method))
            sigma, theta = null_space(problem)
            series.append((sigma, 1, COLOURS[method], MARKERS[method], LABELS[method]))
        singular_values(row[0], series, f"{TITLES[system]}, singular values")

        curves = solve(system, 9, 200)
        row[1].plot(curves.x.T, curves.u.T, color="0.75", linewidth=1.2)
        low, high = data.exact.min(axis=0), data.exact.max(axis=0)
        grid = np.stack(np.meshgrid(*(np.linspace(a, b, 13) for a, b in
                                      zip(low[:2], high[:2]))), axis=-1).reshape(-1, 2)
        jets = np.column_stack([grid, np.zeros(len(grid))])
        field = study.FIELDS["thesis"](jets)[:, :2] @ theta[:, 0]
        field *= np.sign(field[:, 1].sum()) if system == "rotational" else np.sign(field[:, 0].sum())
        field /= data.size[:2]
        field *= 0.11 * data.size[:2] / np.percentile(np.linalg.norm(field, axis=1), 95)
        row[1].quiver(*grid.T, *field.T, color=COLOURS["gmls"], angles="xy",
                      scale_units="xy", scale=1, width=0.004)
        row[1].margins(0.14)
        row[1].set_box_aspect(1)
        row[1].set_title(f"{TITLES[system]}, learned field")
        row[1].set_xlabel("$x$")
        row[1].set_ylabel("$u$")
    save(figure, "symmetries_learned")


def plot_convergence(results):
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    for ax, system in zip(axes, TITLES):
        for method in ("pca", "gmls"):
            name = "pca_convergence" if method == "pca" else "convergence"
            records = [r for r in results[name][system] if r["dictionary"] == "thesis"
                       and r.get("normals", "pca") == method]
            draw(ax, [r["n"] for r in records], records, method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        finish(ax, system, "Number of points $N$")
    axes[0].legend(loc="lower left", frameon=False)
    save(figure, "symmetries_convergence")


def plot_basis(results):
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    for ax, system in zip(axes, TITLES):
        for method in ("pca", "gmls"):
            records = [r for r in results["basis"][system]
                       if r["normals"] == method and r["dictionary"] != "thesis"]
            draw(ax, [int(r["dictionary"]) for r in records], records, method)
        ax.set_yscale("log")
        ax.set_xticks(range(1, 6))
        finish(ax, system, "Degree of the dictionary")
    axes[1].legend(loc="lower right", frameon=False)
    save(figure, "symmetries_basis")


def plot_noise(results):
    """Best settings of each method at each noise level, for the affine dictionary."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    ticks = range(len(study.NOISE_LEVELS))
    for ax, system in zip(axes, TITLES):
        for method in ("pca", "gmls"):
            best = [
                min((r for r in results["noise"][system] if r["level"] == level
                     and r["normals"] == method and r["dictionary"] == "1"),
                    key=lambda r: np.median(r["error"]))
                for level in study.NOISE_LEVELS
            ]
            draw(ax, ticks, best, method)
        ax.set_yscale("log")
        ax.set_xticks(ticks, [f"${100 * level:g}$" for level in study.NOISE_LEVELS])
        finish(ax, system, rf"Noise ({settings.PERCENT} of the size of the data)")
    axes[1].legend(loc="lower right", frameon=False)
    save(figure, "symmetries_noise")


def draw(ax, x, records, method):
    """Median over the samples, with their range as a band."""
    errors = [r["error"] for r in records]
    ax.plot(x, [np.median(e) for e in errors], color=COLOURS[method], marker=MARKERS[method],
            label=LABELS[method])
    ax.fill_between(x, [min(e) for e in errors], [max(e) for e in errors],
                    color=COLOURS[method], alpha=0.15, linewidth=0)


def finish(ax, system, label):
    ax.set_title(TITLES[system])
    ax.set_xlabel(label)
    if ax.get_subplotspec().is_first_col():
        ax.set_ylabel("Error of the symmetry (degrees)")
    ax.grid()


def save(figure, name):
    for extension in ("pdf", "png"):
        figure.savefig(FIGURES / f"{name}.{extension}", dpi=100)
    plt.close(figure)
