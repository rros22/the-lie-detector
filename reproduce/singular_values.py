"""The panel of singular values used for every symmetry detection method of the thesis."""

from matplotlib.ticker import LogLocator, NullLocator


def singular_values(ax, series, title="Singular values", ylabel=True, legend="lower right"):
    """Draw a square panel. ``series`` has a tuple (sigma, count, colour, marker, label) per curve.

    The first ``count`` values, those of the symmetries, have filled markers.
    """
    longest = max(len(sigma) for sigma, *_ in series)
    for sigma, count, colour, marker, label in series:
        index = range(1, len(sigma) + 1)
        ax.semilogy(index, sigma, color=colour, linewidth=1.2, zorder=2)
        ax.semilogy(index[count:], sigma[count:], marker, color=colour, markerfacecolor="white",
                    markeredgewidth=1.4, zorder=3)
        ax.semilogy(index[:count], sigma[:count], marker, color=colour, markeredgewidth=1.4, zorder=3)
        ax.plot([], [], color=colour, marker=marker, linewidth=1.2, label=label)
    step = 1 if longest <= 8 else 2 if longest <= 14 else 4
    ax.set_xticks(range(step, longest + 1, step))
    ax.set_xlim(1 - 0.05 * longest, longest + 0.05 * longest)
    ax.yaxis.set_major_locator(LogLocator(numticks=8))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_box_aspect(1)
    ax.grid(axis="y")
    ax.set_xlabel("Index $j$")
    if ylabel:
        ax.set_ylabel(r"$\sigma_j$")
    ax.set_title(title)
    if legend and len(series) > 1:
        ax.legend(loc=legend, frameon=False)
