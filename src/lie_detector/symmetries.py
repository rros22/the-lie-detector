"""Point symmetries: the vector fields which are tangent to the data (thesis, Section 2.4).

A field s = sum_k theta_k s_k is a symmetry if n . s = 0 at every point of the equation
manifold, for every normal n. Evaluated on the data this is G theta = 0, where the rows
of G are the points (and normals) and its columns the fields of the dictionary.

If there are several normals, G has a row for each. Replacing them by another
orthonormal set multiplies these rows by an orthogonal matrix, which changes neither
G^T G nor its null space. It does not matter which normals are used.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SymmetryProblem:
    """Prolonged fields (N, D, K) and orthonormal normals (N, D - d, D) at the data."""

    fields: np.ndarray
    normals: np.ndarray

    @property
    def matrix(self):
        rows = np.einsum("ncD,nDk->nck", self.normals, self.fields)
        return rows.reshape(-1, self.fields.shape[2])
