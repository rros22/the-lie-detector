"""Figures of oscillator_symmetry_study.py, in the style of ode_symmetry_plots.py."""

import json

import matplotlib.pyplot as plt
import numpy as np

import oscillator_symmetry_study as study
from ode_symmetry_plots import COLOURS, FIGURES, LABELS, MARKERS, draw, save, singular_values
from lie_detector.null_space import null_space
from lie_detector.symmetries import SymmetryProblem


def plot_all():
    results = json.loads(study.RESULTS.read_text())
    FIGURES.mkdir(exist_ok=True)
    plot_learned()
    plot_convergence(results)


def plot_learned():
    """Singular values, and the learned rotation over some solutions."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 7.2), layout="constrained")
    data = study.Data(study.MAIN_SIZE, seed=0)
    series = []
    for method in ("exact", "pca", "gmls"):
        sigma, theta = null_space(SymmetryProblem(data.fields(1), data.normals(method)))
        series.append((sigma, 2, COLOURS[method], MARKERS[method], LABELS[method]))
    singular_values(axes[0], series)
    axes[0].set_ylim(1e-6, 3)

    ax = axes[1]
    t = np.linspace(0, 1, 100)
    for r_0 in (0.5, 1, 1.5):
        for phase in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            r = 1 / np.sqrt(1 - (1 - 1 / r_0**2) * np.exp(-2 * t))
            ax.plot(r * np.cos(phase - t), r * np.sin(phase - t), color="0.75", linewidth=1.2)
    # The combination of the two learned fields without a translation in t.
    labels = study.FIELDS[1].labels
    dt = theta[labels.index("1 d/dt"), :2]
    rotation = theta[:, :2] @ np.array([-dt[1], dt[0]])
    radius, angle = np.meshgrid([0.5, 0.8, 1.1, 1.4], np.linspace(0, 2 * np.pi, 16, False))
    grid = np.column_stack([np.full(radius.size, 0.5), (radius * np.cos(angle)).ravel(),
                            (radius * np.sin(angle)).ravel(), np.zeros((radius.size, 2))])
    field = study.FIELDS[1](grid)[:, 1:3] @ rotation
    field *= np.sign(np.sum(field[:, 1] * grid[:, 1])) * 0.3 / np.linalg.norm(field, axis=1).max()
    ax.quiver(grid[:, 1], grid[:, 2], *field.T, color=COLOURS["gmls"], angles="xy",
              scale_units="xy", scale=1, width=0.005)
    ax.set_aspect("equal")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("Learned rotation")
    save(figure, "oscillator_learned")


def plot_convergence(results):
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    family = [r for r in results["convergence"] if r["ranges"] == "wide" and r["degree"] == 1
              and r["derivative"] == "polynomial"]
    panels = ((axes[0], family, "Family of solutions", ("pca", "gmls")),
              (axes[1], results["limit_cycle"], "Limit cycle", ("pca", "gmls")))
    for ax, records, title, methods in panels:
        for method in methods:
            chosen = [r for r in records if r["normals"] == method]
            draw(ax, [r["n"] for r in chosen], chosen, method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Number of points $N$")
        ax.grid()
    axes[0].set_ylabel("Error of the symmetry (degrees)")
    axes[0].legend(loc="lower left", frameon=False)
    save(figure, "oscillator_convergence")
