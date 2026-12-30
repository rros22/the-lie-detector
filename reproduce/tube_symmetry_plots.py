"""Figures and tables of tube_symmetry_study.py. They only need its saved results."""

import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

import tube_symmetry_study as study
from coefficient_tables import number
from ode_symmetry_plots import COLOURS, FIGURES, LABELS, MARKERS, save, singular_values

METHODS = ("exact", "pca", "gmls")
# The kinds of motion of study.gallery: colour, and label.
MOTIONS = {
    "crosses": ("#2a78d6", "Crosses the tube"),
    "winds": ("#e0662b", "Winds around the wall"),
    "slides": ("#a3247a", "Slides along the wall"),
    "lingers": ("#d9a400", "Lingers near the axis"),
}


def load():
    return json.loads(study.RESULTS.read_text())


def select(records, **conditions):
    return [r for r in records if all(r[k] == v for k, v in conditions.items())]


def fifth(record):
    """The largest singular value of the symmetries, in each of the samples."""
    return [sigma[study.N_SYMMETRIES - 1] for sigma in record["sigma"]]


def plot_all():
    results = load()
    FIGURES.mkdir(exist_ok=True)
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), layout="constrained")
    draw_tube(axes[0], results["trajectories"][1])
    draw_spectrum(axes[1], results["walls"])
    draw_breaking(axes[2], results["walls"], results["smooth"])
    save(figure, "tube_symmetries")

    figure, axes = plt.subplots(1, 3, figsize=(16.5, 6.6), layout="constrained")
    draw_tube(axes[0], results["gallery"], "Tube of atoms, from the side")
    draw_section(axes[1], results["gallery"], "Tube of atoms, along the axis")
    draw_section(axes[2], results["gallery_smooth"], "Smooth tube, along the axis", smooth=True)
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False,
                  columnspacing=1.6, handlelength=1.6)
    save(figure, "tube_trajectories")


def draw_tube(ax, curves, title="Atom in the tube"):
    """The far half of the wall, the region of the samples that we keep, and some trajectories.

    ``curves`` is one trajectory, or a dictionary with one for each of MOTIONS.
    """
    single = not isinstance(curves, dict)
    shade = COLOURS["gmls"] if single else "#5b7083"
    wall, length = study.tube(study.MAIN_WALL)
    tilt, turn = np.radians(14), np.radians(24)

    def project(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2] - length / 2
        across, depth = z * np.cos(turn) + x * np.sin(turn), x * np.cos(turn) - z * np.sin(turn)
        return across, y * np.cos(tilt) + depth * np.sin(tilt)

    far = wall[:, 0] * np.cos(turn) * np.cos(tilt) - wall[:, 1] * np.sin(tilt) > -0.1
    ax.scatter(*project(wall[far]), s=150, color="0.86", edgecolor="0.62", linewidth=0.8)
    angle = np.linspace(0, 2 * np.pi, 200)

    def rims(radius):
        return [np.column_stack(project(np.column_stack(
            [radius * np.cos(angle), radius * np.sin(angle), np.full(200, z)]))) for z in (0, length)]

    for rim in rims(study.RADIUS):
        ax.plot(*rim.T, color="0.62", linewidth=1)
    kept = np.concatenate(rims(study.R_MAX))
    ax.fill(*kept[ConvexHull(kept).vertices].T, color=shade, alpha=0.13, linewidth=0)
    for rim in rims(study.R_MAX):
        ax.plot(*rim.T, color=shade, linewidth=1, alpha=0.6)
    axis = np.array([[0, 0, -0.8], [0, 0, length + 1.2]])
    (x0, x1), (y0, y1) = project(axis)
    ax.annotate("", (x1, y1), (x0, y0),
                arrowprops={"arrowstyle": "->", "color": "#444444", "linestyle": (0, (5, 4))})
    ax.text(x1 + 0.2, y1, "$z$", va="center")
    if single:
        draw_path(ax, *project(np.array(curves)), COLOURS["gmls"])
    else:
        for name, (colour, label) in MOTIONS.items():
            draw_path(ax, *project(np.array(curves[name])), colour)
    ax.set_aspect("equal")
    ax.set_box_aspect(1)
    ax.set_axis_off()
    ax.set_title(title)


def draw_path(ax, u, v, colour, label=None):
    """With a white border, to tell which one is in front, and a dot at the end."""
    ax.plot(u, v, color="white", linewidth=5.5)
    ax.plot(u, v, color=colour, linewidth=3, label=label)
    ax.plot(u[-1], v[-1], "o", color=colour, markersize=13, markeredgecolor="white")


def draw_section(ax, curves, title, smooth=False):
    """The trajectories, seen along the axis."""
    wall, _ = study.tube(study.MAIN_WALL)
    angle = np.linspace(0, 2 * np.pi, 200)
    if smooth:
        ax.plot(study.RADIUS * np.cos(angle), study.RADIUS * np.sin(angle), color="0.8", linewidth=9)
    else:
        ax.scatter(*wall[:, :2].T, s=110, color="0.86", edgecolor="0.62", linewidth=0.8)
    circle = study.R_MAX * np.array([np.cos(angle), np.sin(angle)])
    ax.fill(*circle, color="#5b7083", alpha=0.13, linewidth=0)
    ax.plot(*circle, color="#5b7083", linewidth=1, alpha=0.6)
    for name, (colour, label) in MOTIONS.items():
        draw_path(ax, *np.array(curves[name])[:, :2].T, colour, label)
    ax.plot(0, 0, "+", color="#444444", markersize=12, markeredgewidth=1.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-3.25, 3.25)
    ax.set_ylim(-3.25, 3.25)
    ax.set_title(title)


def draw_spectrum(ax, records):
    series = []
    for method in METHODS:
        record, = select(records, m=study.MAIN_WALL, normals=method)
        sigma = np.median(record["sigma"], axis=0)
        sigma[0] = np.nan                  # d/dt, zero by the assumption on the force
        series.append((sigma, study.N_SYMMETRIES, COLOURS[method], MARKERS[method],
                       LABELS[method]))
    singular_values(ax, series)
    ax.set_ylim(1e-4, 2)


def draw_breaking(ax, records, smooth):
    """Fifth and sixth singular values against the spacing of the wall."""
    for method in METHODS:
        chosen = select(records, normals=method)
        x, y = [study.spacing(r["m"]) for r in chosen], [fifth(r) for r in chosen]
        ax.plot(x, np.median(y, axis=1), color=COLOURS[method], marker=MARKERS[method],
                label=LABELS[method])
        ax.fill_between(x, np.min(y, axis=1), np.max(y, axis=1), color=COLOURS[method],
                        alpha=0.15, linewidth=0)
    # the first field that is not a symmetry. Both methods agree on it to within 3%
    chosen = select(records, normals="gmls")
    sixth = [np.median(r["sigma"], axis=0)[study.N_SYMMETRIES] for r in chosen]
    ax.plot([study.spacing(r["m"]) for r in chosen], sixth, color="0.5", linewidth=1.6)
    ax.text(1.03, 0.86 * min(sixth), r"$\sigma_6$, not a symmetry", color="0.35", ha="right",
            va="top", fontsize=16)
    limit = np.median(fifth(select(smooth, normals="gmls")[0]))
    ax.axhline(limit, color=COLOURS["gmls"], linestyle=(0, (4, 3)), linewidth=1.6)
    ax.text(1.03, 0.86 * limit, "GMLS, smooth tube", ha="right", va="top", fontsize=16)
    ax.set_yscale("log")
    ax.set_ylim(top=0.2)
    ax.set_xlim(0.46, 1.04)
    ax.set_box_aspect(1)
    ax.grid(axis="y")
    ax.set_title("Breaking of the symmetries")
    ax.set_xlabel("Spacing of the wall atoms")
    ax.set_ylabel(r"$\sigma_5$ and $\sigma_6$")


# ----------------------------------------------------------------------------

def print_results():
    """Medians, with the range of the error and of the fifth singular value."""
    results = load()
    for name in study.EXPERIMENTS:
        print(f"\n{name}")
        for r in results.get(name, []):
            if name == "separation":
                distance = np.median(r["median_distance"], axis=0)
                print(f"  m={r['m']} when leaving r < {study.R_MAX}: "
                      f"{np.median(r['distance_when_leaving']):.1e}, at t = 0.5, 1, 2, 3, 4: "
                      + " ".join(f"{d:.1e}" for d in distance[[5, 10, 20, 30, 40]]))
                continue
            setting = " ".join(f"{k}={r[k]}" for k in ("n_runs", "r_max", "scaling", "derivative",
                                                       "interval", "cutoff", "step") if k in r)
            s5, sigma = fifth(r), np.median(r["sigma"], axis=0)
            print(f"  m={r['m']} {r['normals']:5s} {setting:36s} N={np.median(r['n']):6.0f} "
                  f"error {np.median(r['error']):7.4f} [{min(r['error']):.4f}, {max(r['error']):.4f}]"
                  f"  normals {np.median(r['normal_error']):6.3f}"
                  f"  s2-s6 {' '.join(f'{s:.1e}' for s in sigma[1:6])}"
                  f"  s5 [{min(s5):.1e}, {max(s5):.1e}]"
                  + (f"  a {np.median(r['acceleration_error']):.1e}" if "acceleration_error" in r
                     else "") + f"  angles {np.round(np.median(r['angles'], axis=0), 4)}")
    print_table(select(results["walls"], m=study.MAIN_WALL, normals="gmls")[0])


def print_table(record):
    """Coefficients of the first sample, in LaTeX, without the rows of zeros."""
    r = study.N_SYMMETRIES
    print("\n" + r"\begin{tabular}{cc|" + "c" * r + "|" + "c" * r + "}\n\\hline")
    print(rf" & & \multicolumn{{{r}}}{{c|}}{{Singular vectors}} "
          rf"& \multicolumn{{{r}}}{{c}}{{Recovered generators}} \\")
    heads = [rf"\theta_{{{k + 1}}}" for k in range(r)] + list(study.KNOWN)
    print(" & " + "".join(f" & ${h}$" for h in heads) + r" \\")
    symbols = {"t": r"\tau", "x": r"\eta^x", "y": r"\eta^y", "z": r"\eta^z"}
    previous = None
    for row, label in enumerate(study.FIELDS.labels):
        function, variable = label.split(" d/d")
        values = [*record["theta"][row], *record["recovered"][row]]
        if np.abs(values).max() < 5e-4:    # all of them would be printed as zero
            continue
        if variable != previous:
            print("\\hline")
        cells = [f"${symbols[variable]}$" if variable != previous else "", f"${function}$"]
        cells += [number(c) for c in record["theta"][row]]
        cells += [number(c, k != 0) for c, k in zip(record["recovered"][row], study.REFERENCE[row])]
        print(" & ".join(cells) + r" \\")
        previous = variable
    print("\\hline\n\\end{tabular}")
