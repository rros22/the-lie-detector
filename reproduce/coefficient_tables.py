"""Coefficients of the symmetries learned in Section 2.4, for the tables of the thesis.

    python reproduce/coefficient_tables.py NAME     # prints one table, in LaTeX

NAME is one of the EXAMPLES below. The data are those of the figures (seed 0). If there are
several symmetries, the singular vectors are an arbitrary basis of the null space. They are
printed first, and then the combinations of them which are closest to the known generators.
"""

import sys

import numpy as np
import sympy as sp

import oscillator_symmetry_study as oscillator
import pde_symmetry_study as pde
from lie_detector.null_space import closest

T, X, U = sp.symbols("t x u")
Y = sp.Symbol("y")
HEAT = [(1, 0, 0), (0, 1, 0), (2 * T, X, 0), (0, 0, U), (0, 0, 1), (0, 0, X),
        (0, 2 * T, -X * U), (0, 0, X**2 + 2 * T),
        (4 * T**2, 4 * T * X, -(X**2 + 2 * T) * U), (0, 0, X**3 + 6 * X * T)]
BURGERS = [(1, 0, 0), (0, 1, 0), (0, T, 1), (2 * T, X, -U), (T**2, T * X, X - T * U)]
SHOCK = [(f, f / 2, 0) for f in (sp.Integer(1), T, X, U)]


# Data, estimate of the normals, degree of the dictionary, known symmetries and their names.
EXAMPLES = {
    "oscillator": (lambda seed: oscillator.Data(oscillator.MAIN_SIZE, seed), "gmls", 1,
                   [(1, 0, 0), (0, -Y, X)], [r"\partial_t", r"X_{\text{rot}}"]),
    "heat_single": (lambda seed: pde.Single("heat", 160, seed), "gmls", 1, [(2 * T, X, -U)],
                    ["X"]),
    "burgers_single": (lambda seed: pde.Single("burgers", 160, seed), "gmls", 1, SHOCK,
                       ["Z", "tZ", "xZ", "uZ"]),
    "heat_1": (lambda seed: pde.HeatFamily(seed), "pca", 1, HEAT[:6],
               [f"X_{k}" for k in range(1, 7)]),
    "heat_3": (lambda seed: pde.HeatFamily(seed), "pca", 3, HEAT,
               [f"X_{{{k}}}" for k in range(1, 11)]),
    "burgers_2": (lambda seed: pde.BurgersFamily(seed), "gmls", 2, BURGERS,
                  [f"Y_{k}" for k in range(1, 6)]),
}


def learn(name, seed=0):
    """Labels, known coefficients, singular vectors, closest combinations and angles."""
    make, normals, degree, known, _ = EXAMPLES[name]
    data = make(seed)
    if name == "oscillator":
        dictionary, variables = oscillator.FIELDS[degree], (T, X, Y)
    else:
        dictionary, variables = pde.FIELDS[data.equation, degree], (T, X, U)
    labels = [tuple(label.rsplit(" d/d", 1)) for label in dictionary.labels]
    index = [str(v) for v in variables].index
    known = np.array([
        [sp.Poly(field[index(v)], *variables).coeff_monomial(sp.sympify(f)) for f, v in labels]
        for field in known], dtype=float).T
    theta = data.learn(data.normals(normals), degree)[2][:, :known.shape[1]]
    theta = theta / np.linalg.norm(theta, axis=0)
    fields = dictionary(data.points)[:, :3] / data.size[:3, None]
    return labels, known, theta, *closest(theta, known, fields)


def monomial(text):
    """In the order t, x, y, u."""
    powers = sp.sympify(text).as_powers_dict()
    factors = [str(v) + (f"^{powers[v]}" if powers[v] > 1 else "") for v in (T, X, Y, U)
               if powers.get(v, 0)]
    return "".join(factors) or "1"


def number(value, bold=False):
    text = f"{value:.3f}"
    if abs(float(text)) == 0:
        return "$0$"
    return f"$\\mathbf{{{text}}}$" if bold else f"${text}$"


def print_table(name, recovered_only=False, smallest=0.0):
    """Rows whose recovered coefficients are all below ``smallest`` are left out."""
    labels, known, theta, recovered, angles = learn(name)
    r, names = theta.shape[1], EXAMPLES[name][-1]
    raw = 0 if recovered_only else r
    print(r"\begin{tabular}{cc|" + ("c" * r + "|" if raw else "") + "c" * r + "}\n\\hline")
    if raw:
        print(rf" & & \multicolumn{{{r}}}{{c|}}{{Singular vectors}} "
              rf"& \multicolumn{{{r}}}{{c}}{{Recovered generators}} \\")
    heads = [rf"\theta_{{{k + 1}}}" for k in range(raw)] + names
    print(" & " + "".join(f" & ${h}$" for h in heads) + r" \\")
    # tau and xi go with the independent variables, and eta with the dependent ones.
    symbols = {"t": r"\tau", "x": r"\eta^x" if name == "oscillator" else r"\xi", "y": r"\eta^y", "u": r"\eta"}
    for v, symbol in symbols.items():
        rows = [row for row, label in enumerate(labels) if label[1] == v
                and np.abs(recovered[row]).max() >= smallest]
        if rows:
            print("\\hline")
        for row in rows:
            cells = [f"${symbol}$" if row == rows[0] else "", f"${monomial(labels[row][0])}$"]
            cells += [number(c) for c in theta[row, :raw]]
            cells += [number(c, k != 0) for c, k in zip(recovered[row], known[row])]
            print(" & ".join(cells) + r" \\")
    print("\\hline\n\\end{tabular}")
    print("angles:", np.array2string(angles, precision=2), file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:
        sys.exit(__doc__)
    print_table(sys.argv[1], **({"recovered_only": True, "smallest": 0.01}
                                if sys.argv[1] == "heat_3" else {}))
