"""Samples of solutions of a system of ODEs, from arrays or from a CSV file."""

import csv
from dataclasses import dataclass

import numpy as np

from .derivatives import derivatives_along_curves


@dataclass(frozen=True)
class Trajectories:
    """Samples (x, u) of several solutions, which may have different lengths.

    Attributes
    ----------
    curve : array (N,)
        Which solution each sample belongs to. Any labels will do.
    x : array (N,)
        Independent variable. Within each solution the samples have increasing x.
    u : array (N, m)
        Dependent variables.
    names : tuple of str
        Names of x and of the components of u, used in the formulas.
    """

    curve: np.ndarray
    x: np.ndarray
    u: np.ndarray
    names: tuple

    @classmethod
    def from_arrays(cls, curve, x, u, names=None):
        """Sorts the samples by solution, and then by x."""
        curve, x, u = np.asarray(curve), np.asarray(x, float), np.asarray(u, float)
        u = u.reshape(len(x), -1)
        labels = np.unique(curve, return_inverse=True)[1]
        order = np.lexsort([x, labels])
        curve, x, u = curve[order], x[order], u[order]
        if not (np.isfinite(x).all() and np.isfinite(u).all()):
            raise ValueError("the data contain missing or infinite values")
        if np.any((np.diff(x) == 0) & (curve[1:] == curve[:-1])):
            raise ValueError("a solution has two samples with the same value of x")
        if names is None:
            m = u.shape[1]
            names = ("x", "u") if m == 1 else ("x", *(f"u{a + 1}" for a in range(m)))
        if len(names) != u.shape[1] + 1:
            raise ValueError("expected one name for x and one for each component of u")
        if len(set(names)) < len(names) or not all(name.isidentifier() for name in names):
            raise ValueError(f"the names must be different, and valid names of variables: {names}")
        return cls(curve, x, u, tuple(names))

    @classmethod
    def from_grid(cls, x, u, names=None):
        """From arrays (n_curves, n_samples) and (n_curves, n_samples, m)."""
        curve = np.repeat(np.arange(len(x)), x.shape[1])
        return cls.from_arrays(curve, x.ravel(), u.reshape(x.size, -1), names)

    @classmethod
    def from_csv(cls, path):
        """From a file with a header and the columns: solution, x, u_1, ..., u_m.

        The names of the variables are taken from the header.
        """
        with open(path, newline="", encoding="utf-8-sig") as file:
            header, *rows = [row for row in csv.reader(file) if row]
        if len(header) < 3:
            raise ValueError("expected at least three columns: solution, x and u")
        if any(len(row) != len(header) for row in rows):
            raise ValueError("some rows have more or fewer values than the header")
        columns = list(zip(*rows))
        values = np.array(columns[1:], dtype=float)
        return cls.from_arrays(columns[0], values[0], values[1:].T, [h.strip() for h in header[1:]])

    def to_csv(self, path):
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["solution", *self.names])
            writer.writerows([c, repr(float(x)), *(repr(float(v)) for v in u)]
                             for c, x, u in zip(self.curve, self.x, self.u))

    def __len__(self):
        return len(self.x)

    def split(self, values):
        """Divide an array with one row per sample into one array for each solution."""
        return np.split(values, np.flatnonzero(self.curve[1:] != self.curve[:-1]) + 1)

    def derivative(self, window=9, degree=6):
        """u_x at every sample (N, m), from polynomial fits along each solution.

        Each fit uses ``window`` consecutive samples. For noisy data use a wider window and a
        lower degree, such as 15 and 4.
        """
        if window <= degree:
            raise ValueError("the window must be larger than the degree")
        slopes = []
        for x, u in zip(self.split(self.x), self.split(self.u)):
            if len(x) < window:
                raise ValueError(f"a solution has {len(x)} samples, fewer than the window ({window})")
            slopes.append(derivatives_along_curves(np.tile(x, (u.shape[1], 1)), u.T, window, degree).T)
        return np.concatenate(slopes)
