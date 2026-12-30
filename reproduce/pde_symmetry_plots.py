"""Figures of pde_symmetry_study.py, in the style of ode_symmetry_plots.py."""

import json

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from scipy.integrate import solve_ivp

import settings
import pde_symmetry_study as study
from ode_symmetry_plots import COLOURS, FIGURES, draw, save, singular_values

TITLES = {"heat": "Heat equation", "burgers": "Burgers' equation"}
# The best estimate of the normals of each equation manifold: flat, and curved.
BEST = {"heat": "pca", "burgers": "gmls"}
LABELS = {"pca": "local PCA", "gmls": "GMLS"}


def plot_all():
    results = json.loads(study.RESULTS.read_text())
    FIGURES.mkdir(exist_ok=True)
    plot_singular_values(results)
    plot_dictionary(results)
    plot_convergence(results)
    plot_tangent_fields()
    plot_mappings()


def plot_singular_values(results):
    """One solution against a family of solutions."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 7.8), layout="constrained", sharey=True)
    for ax, equation in zip(axes, TITLES):
        single = next(r for r in results["single"][equation]
                      if r["n"] == study.SIDES[-1]**2 and r["derivatives"] == "estimated"
                      and r["normals"] == "gmls")
        family = next(r for r in results["family"][equation] if r["degree"] == 1
                      and r["derivatives"] == "estimated" and r["normals"] == BEST[equation])
        singular_values(ax, [
            (np.median(single["sigma"], axis=0), study.N_SINGLE[equation][1], COLOURS["gmls"], "o",
             "One solution (GMLS)"),
            (np.median(family["sigma"], axis=0), study.N_FAMILY[equation][1], "0.45", "^",
             f"Family of solutions ({LABELS[BEST[equation]]})")],
            TITLES[equation], ylabel=ax is axes[0], legend="lower right")
    save(figure, "pde_singular_values")


def plot_dictionary(results):
    """Compare the leading singular values as the dictionary grows."""
    figure, axes = plt.subplots(2, 3, figsize=(14, 10.4), layout="constrained",
                                sharex=True, sharey=True)
    for row, equation in zip(axes, TITLES):
        for degree, ax in enumerate(row, 1):
            series = []
            for method, marker, label in (("pca", "^", "Local PCA"), ("gmls", "o", "GMLS")):
                record = next(r for r in results["family"][equation] if r["degree"] == degree
                              and r["derivatives"] == "estimated" and r["normals"] == method)
                sigma = np.median(record["sigma"], axis=0)[:12]
                series.append((sigma, study.N_FAMILY[equation][degree], COLOURS[method], marker,
                               label))
            singular_values(ax, series, f"{TITLES[equation]}, degree {degree}",
                            ylabel=degree == 1,
                            legend="lower right" if ax is axes[0, 0] else None)
            if equation == "heat":
                ax.set_xlabel("")
    save(figure, "pde_dictionary")


def plot_convergence(results):
    """Symmetries of one solution."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained", sharey=True)
    for ax, equation in zip(axes, TITLES):
        for method in ("pca", "gmls"):
            records = [r for r in results["single"][equation] if r["normals"] == method
                       and r["derivatives"] == "estimated"]
            draw(ax, [r["n"] for r in records], records, method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(TITLES[equation])
        ax.set_xlabel("Number of points $N$")
        ax.grid()
    axes[0].set_ylabel("Error of the symmetry (degrees)")
    axes[0].legend(loc="lower left", frameon=False)
    save(figure, "pde_convergence")


# ----------------------------------------------------------------------------
# Learned fields in the space (t, x, u)
# ----------------------------------------------------------------------------

def vector_field(equation, degree, coefficients):
    """The learned field as a function of points (N, 3)."""
    n_jet = len(study.JETS[equation].names)

    def field(points):
        jets = np.zeros((len(points), n_jet))
        jets[:, :3] = points
        return study.FIELDS[equation, degree](jets)[:, :3] @ coefficients
    return field


def closest_learned(data, degree, known):
    """The field closest to a known one, among the learned symmetries of the equation."""
    _, _, theta = data.learn(data.normals(BEST[data.equation]), degree)
    space = theta[:, :data.n_symmetries[degree]]
    base = study.FIELDS[data.equation, degree](data.points)[:, :3] / data.size[:3, None]
    values = sp.lambdify([study.T, study.X, study.U], known, "numpy")(*data.points[:, :3].T)
    target = study.stack(values, len(base)) / data.size[:3]
    fit = np.linalg.lstsq((base @ space).reshape(-1, space.shape[1]), target.ravel(), rcond=None)
    return vector_field(data.equation, degree, space @ fit[0])


class Arrow3D(FancyArrowPatch):
    """An arrow between two points in space, whose head is drawn on the page."""

    def __init__(self, start, end, **settings):
        super().__init__((0, 0), (0, 0), **settings)
        self.ends = np.transpose([start, end])

    def do_3d_projection(self, renderer=None):
        x, y, z = proj3d.proj_transform(*self.ends, self.axes.M)
        self.set_positions((x[0], y[0]), (x[1], y[1]))
        return z.min()


def surface_axes(figure, position, equation, view):
    ax = figure.add_subplot(1, 2, position, projection="3d", computed_zorder=False)
    ax.view_init(*view)
    ax.set_box_aspect((4, 4, 3), zoom=0.92)              # leaves room for the label of u
    ax.set_title(TITLES[equation], y=1.0)
    ax.set_xlabel("$x$", labelpad=8)
    ax.set_ylabel("$t$", labelpad=8)
    ax.set_zlabel("$u$", labelpad=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("0.85")
        axis._axinfo["grid"].update(color="0.92")
        axis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
    return ax


def draw_surface(ax, points, colour, zorder, alpha=0.35):
    """``points`` is a grid (n_t, n_x, 3) with coordinates (t, x, u)."""
    t, x, u = np.moveaxis(points, -1, 0)
    ax.plot_surface(x, t, u, color=colour, alpha=alpha, linewidth=0, zorder=zorder, shade=False,
                    rstride=1, cstride=1)
    ax.plot_wireframe(x, t, u, color=colour, linewidth=0.7, alpha=0.8, zorder=zorder + 0.1,
                      rcount=9, ccount=13)


def grid_on(solution, t_range, x_range, n_t, n_x):
    t, x = np.meshgrid(np.linspace(*t_range, n_t), np.linspace(*x_range, n_x), indexing="ij")
    return np.stack([t, x, solution(t, x)], axis=-1)


def plot_tangent_fields():
    """The symmetry learned from a single solution, over its surface."""
    settings = {"heat": ((0.6, 2.4), (-3, 3), (30, -58)),
                "burgers": ((-2, 2), (-3, 3), (30, -58))}
    figure = plt.figure(figsize=(14, 6.6), layout="constrained")
    for position, (equation, (t_range, x_range, view)) in enumerate(settings.items(), 1):
        solution = sp.lambdify([study.T, study.X], study.SOLUTION[equation], "numpy")
        data = study.Single(equation, study.SIDES[-1], seed=0)
        _, _, theta = data.learn(data.normals("gmls"))
        space = theta[:, :data.n_symmetries[1]]
        if equation == "burgers":  # of the four fields, the one closest to d/dt + 1/2 d/dx
            labels = study.FIELDS[equation, 1].labels
            target = np.zeros(len(labels))
            target[[labels.index("1 d/dt"), labels.index("1 d/dx")]] = 1, 0.5
            coefficients = space @ np.linalg.lstsq(space, target, rcond=None)[0]
        else:
            coefficients = space[:, 0]
        field = vector_field(equation, 1, coefficients)

        ax = surface_axes(figure, position, equation, view)
        draw_surface(ax, grid_on(solution, t_range, x_range, 41, 61), "0.6", 1)
        # The part of the solution which was observed.
        square = study.SQUARE[equation]
        draw_surface(ax, grid_on(solution, square, square, 15, 15), COLOURS["pca"], 2, 0.7)
        inner = [np.array(r) + 0.06 * np.ptp(r) * np.array([1, -1]) for r in (t_range, x_range)]
        points = grid_on(solution, *inner, 5, 9).reshape(-1, 3)
        arrows = field(points)
        arrows *= np.sign(arrows[:, 0].sum()) * 0.55 / np.percentile(
            np.linalg.norm(arrows, axis=1), 90)
        for start, arrow in zip(points[:, [1, 0, 2]], arrows[:, [1, 0, 2]]):
            ax.add_artist(Arrow3D(start, start + arrow, color=COLOURS["gmls"], linewidth=1.6,
                                  arrowstyle="-|>", mutation_scale=11, shrinkA=0, shrinkB=0,
                                  zorder=5))
    save(figure, "pde_tangent_fields")


# Known symmetry, its exact flow, solution, and region to draw.
MAPPINGS = {
    "heat": {
        "degree": 2, "known": (0, 2 * study.T, -study.X * study.U),
        "flow": lambda e, t, x, u: (t, x + 2 * e * t, u * np.exp(-e * x - e**2 * t)),
        "solution": lambda t, x: np.exp(-x**2 / (4 * (t + 0.3))) / np.sqrt(t + 0.3),
        "x": (-3, 3), "u": (-0.1, 1.6),
    },
    "burgers": {
        "degree": 1, "known": (0, study.T, 1),
        "flow": lambda e, t, x, u: (t, x + e * t, u + e),
        "solution": sp.lambdify([study.T, study.X], study.SOLUTION["burgers"], "numpy"),
        "x": (-3, 3), "u": (-0.15, 1.75),
    },
}
STEPS = [0, 0.2, 0.4, 0.6]                               # along the flow, for both equations
SLICE = 0.5                                              # time at which they are drawn
PURPLES = ["#c9b6ec", "#a585dd", "#7c4dcc", "#4a2391"]


def learned_flow(field, points, steps):
    """Move the points along the learned field. Returns (len(steps), N, 3)."""
    shape = points.shape
    solution = solve_ivp(lambda _, z: field(z.reshape(shape)).ravel(), (0, steps[-1]),
                         points.ravel(), t_eval=steps, rtol=1e-8, atol=1e-10)
    return solution.y.T.reshape(len(steps), *shape)


def plot_mappings():
    """A solution, carried onto others by a learned symmetry of the equation."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for ax, (equation, m) in zip(axes, MAPPINGS.items()):
        field = closest_learned(study.FAMILIES[equation](seed=0), m["degree"], m["known"])
        x = np.linspace(m["x"][0] - 3, m["x"][1] + 3, 800)
        start = np.column_stack([np.full_like(x, SLICE), x, m["solution"](SLICE, x)])
        images = learned_flow(field, start, STEPS)
        visible = np.abs(x) <= m["x"][1]
        worst = 0
        for k, (step, image) in enumerate(zip(STEPS, images)):
            exact = np.stack(m["flow"](step, *start.T), axis=-1)
            worst = max(worst, np.abs(image - exact)[visible, 2].max() / np.ptp(exact[visible, 2]))
            ax.plot(image[:, 1], image[:, 2], color=PURPLES[k], linewidth=2.5, zorder=3,
                    label=f"$\\varepsilon = {step:.1f}$")
            if k:
                ax.plot(exact[:, 1], exact[:, 2], color="#191919", linewidth=1.2, zorder=4,
                        linestyle=(0, (4, 4)), label="Exact" if k == 3 else None)
        print(f"{equation}: largest error of u, relative to its size: {worst:.2g}")

        grid = np.stack(np.meshgrid(*(
            np.linspace(low + 0.06 * (high - low), high - 0.06 * (high - low), n)
            for (low, high), n in ((m["x"], 14), (m["u"], 10)))), axis=-1)
        grid = grid.reshape(-1, 2)
        arrows = field(np.column_stack([np.full(len(grid), SLICE), grid]))[:, 1:]
        length = np.linalg.norm(arrows / [np.ptp(m["x"]), np.ptp(m["u"])], axis=1)
        ax.quiver(*grid.T, *arrows.T * 0.07 / np.percentile(length, 90), color="0.72",
                  angles="xy", scale_units="xy", scale=1, width=0.0032, zorder=1)
        ax.set_xlim(*m["x"])
        ax.set_ylim(*m["u"])
        ax.set_title(TITLES[equation])
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u$")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    save(figure, "pde_mappings")
