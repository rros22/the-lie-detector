"""Figures of normal_field_study.py."""

import json

import matplotlib.pyplot as plt
import numpy as np

import settings
import normal_field_study as study
from lie_detector import normal_fields as normals
from lie_detector.spectral_calculus import SpectralExteriorCalculus, diffusion_maps

COLOURS = {"projector": "#f47230", "eigenforms": "#257de0", "pca": "#00b894", "gmls": "#7c4dcc"}
LOCAL = ("pca", "gmls")  # the methods without a basis
MARKERS = {"eigenforms": "o", "projector": "s", "pca": "^", "gmls": "D"}
LABELS = {"eigenforms": "Eigenforms", "projector": "Projector", "pca": "Local PCA",
          "gmls": "GMLS"}
INK, MUTED = "#191919", "#666666"
VIEWS = {"bernoulli": (25, -60), "cosine": (28, -55)}
LARGEST_ANGLE = 10  # top of the colour scale, in degrees

plt.rcParams.update({
    "text.usetex": settings.LATEX, "font.family": "serif", "font.serif": [settings.FONT],
    "font.size": 20, "axes.labelsize": 20, "axes.titlesize": 20, "legend.fontsize": 18,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": "0.9", "lines.linewidth": 2, "lines.markersize": 8, "text.color": INK,
})


def plot_all():
    results = json.loads(study.RESULTS.read_text())
    study.FIGURES.mkdir(exist_ok=True)
    plot_local_pca()
    for system in study.SYSTEMS:
        m = study.make(system, 20, 30)
        basis = diffusion_maps(m.points, study.N_EIGENFUNCTIONS, study.BANDWIDTH)
        plot_eigenfunctions(system, m, basis)
        plot_eigenforms(system, m, basis)
        plot_normals(system, m, basis)
    plot_comparison()
    plot_convergence(results)
    plot_noise(results)
    plot_noise_best(results)


# ----------------------------------------------------------------------------
# Fields on the surface
# ----------------------------------------------------------------------------

def plot_local_pca(centre=(0.7, 0.6, 0.5)):
    """The neighbours of a point, and the frame that local PCA finds there."""
    m = study.make("bernoulli", 20, 30)
    p = m.points[np.argmin(np.linalg.norm(m.points - centre, axis=1))]
    distance = np.linalg.norm(m.points - p, axis=1)
    near = np.argsort(distance)[:study.N_NEIGHBOURS]
    patch, rest = m.points[near], np.delete(m.points, near, axis=0)
    values, frame = np.linalg.eigh(np.cov(patch.T))
    normal, second, first = frame.T
    normal, first, second = (v * np.sign(v[k]) for v, k in ((normal, 2), (first, 2), (second, 0)))
    radius = 1.08 * distance[near].max()
    figure, axes = surface_axes(1, 2, "bernoulli", (14, 6.8))
    axes[0].scatter(*rest.T, color="0.75", s=12, depthshade=False)
    axes[0].scatter(*patch.T, color=COLOURS["pca"], s=26, depthshade=False)
    axes[0].set_title(f"$k={len(patch)}$ nearest neighbours of $p$", y=0.97)
    axes[0].text(*(p + 0.26 * normal), "$p$", ha="center", va="center", zorder=9)
    axes[0].plot(*np.stack([p, p + 0.2 * normal]).T, color=INK, linewidth=1, zorder=5)
    ax = axes[1]
    a, b = np.meshgrid([-radius, radius], [-radius, radius])
    ax.plot_surface(*(p[:, None, None] + first[:, None, None] * a + second[:, None, None] * b),
                    color=COLOURS["pca"], alpha=0.18, edgecolor=COLOURS["pca"], linewidth=0.8, shade=False,
                    zorder=1)
    ax.scatter(*patch.T, color=COLOURS["pca"], s=60, depthshade=False, zorder=2)
    for direction, colour, label in ((first, INK, "$e_1$"), (second, INK, "$e_2$"),
                                     (normal, COLOURS["gmls"], r"$\hat n = e_3$")):
        ax.quiver(*p, *(0.85 * radius * direction), color=colour, linewidth=2.8, arrow_length_ratio=0.16,
                  zorder=4)
        ax.text(*(p + 1.04 * radius * direction), label, color=colour, ha="center", va="center", zorder=5)
    ax.text(*(p - 0.45 * radius * first - 1.08 * radius * second), r"$T_p\mathcal{M}$", color="#00785f",
            ha="right", va="center", zorder=5)
    ax.set_title("Local PCA at $p$, enlarged", y=0.97)
    for setter, ticker, c, half in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim),
                                       (ax.set_xticks, ax.set_yticks, ax.set_zticks), p,
                                       radius * np.array([1, 1, 0.85])):      # equal scales
        setter(c - half, c + half)
        ticks = np.arange(0, 1.01, 0.1)
        ticker(ticks[np.abs(ticks - c) < half])
    for ax in axes:
        ax.computed_zorder = False
        ax.scatter(*p, color=INK, s=70, depthshade=False, zorder=6)
    save(figure, "local_pca_bernoulli")


def plot_eigenfunctions(system, m, basis):
    figure, axes = surface_axes(2, 2, system, (13, 12))
    limit = np.abs(basis.eigenfunctions[:, 1:5]).max()
    for k, ax in enumerate(axes.flat, start=1):
        ax.scatter(*m.points.T, c=basis.eigenfunctions[:, k], cmap="RdBu_r",
                   vmin=-limit, vmax=limit, s=18, depthshade=False)
        ax.set_title(rf"$\lambda_{k + 1} = {basis.eigenvalues[k]:.2f}$", y=0.97)
    save(figure, f"{system}_eigenfunctions")


def plot_eigenforms(system, m, basis):
    calculus = SpectralExteriorCalculus(basis, study.N_FRAME)
    spectrum = calculus.one_laplacian()
    figure, axes = surface_axes(2, 2, system, (13, 12))
    for r, ax in enumerate(axes.flat):
        arrows = calculus.pushforward(spectrum.eigenforms[r], m.points)
        arrows = 0.12 * arrows / np.percentile(np.linalg.norm(arrows, axis=1), 98)
        ax.scatter(*m.points.T, color="0.8", s=8, depthshade=False)
        ax.quiver(*m.points.T, *arrows.T, color=COLOURS["eigenforms"], linewidth=1)
        ax.set_title(rf"$\nu_{r + 1} = {spectrum.eigenvalues[r]:.2f}$", y=0.97)
    save(figure, f"{system}_eigenforms")


def plot_normals(system, m, basis):
    """The two spectral estimates against the exact normals."""
    figure, axes = surface_axes(1, 2, system, (14, 6.8))
    shown = np.arange(len(m.points)).reshape(20, 30)[::2, ::2].ravel()
    for ax, method in zip(axes, ("projector", "eigenforms")):
        estimate = study.estimate(method, m.points, basis)
        sign = np.sign(np.sum(estimate * m.normals, axis=1, keepdims=True))
        ax.scatter(*m.points.T, color="0.8", s=6, depthshade=False)
        for field, colour, label in ((m.normals, INK, "Exact"),
                                     (sign * estimate, COLOURS[method], LABELS[method])):
            ax.quiver(*m.points[shown].T, *field[shown].T, length=0.14, color=colour,
                      linewidth=1.3, label=label)
        ax.legend(loc="upper left", frameon=False)
    save(figure, f"{system}_normals")


def plot_comparison():
    """Where each method fails, and the distribution of its errors."""
    figure = plt.figure(figsize=(15.5, 9.5), layout="constrained")
    grid = figure.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], wspace=0.06)
    for row, system in enumerate(study.SYSTEMS):
        m = study.make(system, 50, 50)
        basis = diffusion_maps(m.points, study.N_EIGENFUNCTIONS, study.BANDWIDTH)
        curves = figure.add_subplot(grid[row, 2])
        maps = []
        for column, method in enumerate(COLOURS):
            error = normals.angle_error(study.estimate(method, m.points, basis), m.normals)
            share = 100 * np.arange(1, len(error) + 1) / len(error)
            curves.plot(np.append(np.sort(error), 90), np.append(share, 100),
                        color=COLOURS[method], label=LABELS[method])
            if method in LOCAL:
                continue
            ax = figure.add_subplot(grid[row, column], projection="3d")
            style_surface(ax, system)
            order = np.argsort(error)  # draw the largest errors on top
            image = ax.scatter(*m.points[order].T, c=error[order], cmap="Blues",
                               vmin=0, vmax=LARGEST_ANGLE, s=13, depthshade=False,
                               edgecolors="0.6", linewidths=0.15)
            ax.set_title(f"{LABELS[method]}, {study.SYSTEMS[system]}", y=0.98)
            maps.append(ax)
        figure.colorbar(image, ax=maps, shrink=0.7, pad=0.04, extend="max",
                        label="Angle error (degrees)")
        curves.set_xlim(0, 20)
        curves.set_ylim(0, 102)
        curves.set_xlabel("Angle error (degrees)")
        curves.set_ylabel(rf"Points with smaller error ({settings.PERCENT})")
        curves.grid()
        curves.legend(loc="lower right", frameon=False)
    save(figure, "normals_comparison")


# ----------------------------------------------------------------------------
# Convergence and noise
# ----------------------------------------------------------------------------

def plot_convergence(results):
    figure, axes = plt.subplots(2, 2, figsize=(14, 11), layout="constrained", sharey="row")
    shades = ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]
    for row, (system, title) in zip(axes, study.SYSTEMS.items()):
        runs = results[system]["convergence"]
        for run, shade, marker in zip(runs[1:], shades, "o^sD"):
            row[0].loglog(run["sizes"], run["projector"], color=shade, marker=marker,
                          label=rf"$N = {run['n']}$")
        row[0].set_title(f"Projector, {title}")
        row[0].set_xlabel("Number of eigenfunctions $K$")
        row[0].legend(loc="lower left", frameon=False)
        set_ticks(row[0].xaxis, [30, 50, 100, 200])

        n = [run["n"] for run in runs]
        for method in COLOURS:
            error = [
                run[method] if method in LOCAL else run[method][run["sizes"].index(run["matched"])]
                for run in runs
            ]
            row[1].loglog(n, error, color=COLOURS[method], marker=MARKERS[method],
                          label=LABELS[method])
        fixed = [run["projector"][run["sizes"].index(100)] for run in runs if 100 in run["sizes"]]
        row[1].loglog(n[-len(fixed):], fixed, "--", color=COLOURS["projector"], marker="s",
                      markerfacecolor="white", label="Projector, $K = 100$")
        row[1].set_title(rf"$K = 4\sqrt{{N}}$, {title}")
        row[1].set_xlabel("Number of points $N$")
        if system == "cosine":  # in the other panel it would cover the curves
            row[1].legend(loc="lower left", frameon=False)
        set_ticks(row[1].xaxis, n)
        row[0].set_ylabel("Mean angle error (degrees)")
        set_ticks(row[0].yaxis, [0.2, 0.5, 1, 2, 5, 10] if system == "bernoulli" else [1, 2, 5, 10, 20])
        for ax in row:
            ax.grid()
    save(figure, "normals_convergence")


def plot_noise(results):
    figure, axes = plt.subplots(2, 2, figsize=(14, 11), layout="constrained", sharey="row")
    for row, (system, title) in zip(axes, study.SYSTEMS.items()):
        for ax, tuned in zip(row, (False, True)):
            draw_noise(ax, results[system]["noise"], tuned)
            ax.set_title(f"{'Best' if tuned else 'Fixed'} settings, {title}")
            ax.set_xlabel(rf"Noise ({settings.PERCENT} of the size of the data)")
            ax.set_ylim(bottom=0)
            ax.grid()
            ax.legend(loc="upper left", frameon=False)
        row[0].set_ylabel("Mean angle error (degrees)")
    save(figure, "normals_noise")


def plot_noise_best(results):
    """Only the errors with the best settings, one panel per system."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.8), layout="constrained", sharey=True)
    for ax, (system, title) in zip(axes, study.SYSTEMS.items()):
        draw_noise(ax, results[system]["noise"], tuned=True)
        ax.set_title(title)
        ax.set_xlabel(rf"Noise ({settings.PERCENT} of the size of the data)")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid()
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Mean angle error (degrees)")
    save(figure, "normals_noise_best")


def draw_noise(ax, samples, tuned):
    """Mean and spread over the samples, with fixed settings or the best at each level."""
    spectral = f"{study.BANDWIDTH},{study.N_EIGENFUNCTIONS}"
    defaults = {"eigenforms": spectral, "projector": spectral, "pca": str(study.N_NEIGHBOURS),
                "gmls": "{},{}".format(*study.GMLS)}
    for method, colour in COLOURS.items():
        centre, spread = [], []
        for level in study.NOISE_LEVELS:
            runs = [sample[method] for sample in samples if sample["level"] == level]
            means = {key: np.mean([run[key] for run in runs]) for key in runs[0]}
            key = min(means, key=means.get) if tuned else defaults[method]
            centre.append(means[key])
            spread.append(np.std([run[key] for run in runs]))
        ax.errorbar(100 * np.array(study.NOISE_LEVELS), centre, spread, color=colour,
                    marker=MARKERS[method], capsize=4, label=LABELS[method])


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def surface_axes(n_rows, n_columns, system, size):
    figure, axes = plt.subplots(n_rows, n_columns, figsize=size, layout="constrained",
                                subplot_kw={"projection": "3d"})
    for ax in axes.flat:
        style_surface(ax, system)
    return figure, axes


def style_surface(ax, system):
    ax.view_init(*VIEWS[system])
    ax.set_box_aspect((1, 1, 0.85), zoom=0.88)
    for axis, name in ((ax.xaxis, "x"), (ax.yaxis, "u"), (ax.zaxis, "u_x")):
        axis.set_ticks([0, 0.5, 1])
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = "0.9"
        axis.set_rotate_label(False)
        axis.set_label_text(f"${name}$")
        axis.labelpad = 8


def set_ticks(axis, values):
    axis.set_ticks(values, [f"${v}$" for v in values])
    axis.set_ticks([], minor=True)


def save(figure, name):
    for extension in ("pdf", "svg", "png"):
        figure.savefig(study.FIGURES / f"{name}.{extension}", dpi=100)
    plt.close(figure)
