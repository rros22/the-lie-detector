"""Galerkin method for the eigenforms of the Laplacian on 1-forms (Sections 2.5 and 5)."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .tensors import antisymmetrise


@dataclass(frozen=True)
class OneFormSpectrum:
    """Eigenvalues and eigenforms of the 1-Laplacian.

    Attributes
    ----------
    eigenvalues : array (R,)
        Sorted by absolute value. The number of them close to zero estimates the
        first Betti number, i.e. the number of independent holes. The exact ones
        are non-negative; a clearly negative value is an artefact of expanding
        products in finitely many eigenfunctions, and should not be trusted.
    eigenforms : array (R, M, M)
        ``eigenforms[r]`` holds the frame coefficients w_ij of the r-th eigenform,
        w = sum_ij w_ij phi_i d(phi_j), whichever frame was used to compute it.
        They have unit Hodge norm.
    """

    eigenvalues: np.ndarray
    eigenforms: np.ndarray

    def __len__(self):
        return len(self.eigenvalues)


def solve_one_laplacian(grammian, energy, antisymmetric=True, tolerance=1e-3):
    """Solve E a = nu G a on the well-conditioned part of the frame.

    Parameters
    ----------
    grammian, energy : arrays (M, M, M, M)
        The tensors G and E of the frame b^ij = phi_i d(phi_j).
    antisymmetric : bool
        Work with the less redundant frame b^ij - b^ji, as in the paper's examples.
    tolerance : float
        Directions whose Sobolev norm is below ``tolerance`` times the largest one
        are treated as redundant and discarded, except for the first of them.

    Notes
    -----
    Two details matter in practice and are not spelled out in the paper.

    * The first direction below the tolerance is kept, as in the authors' code.
      The paper's text does not mention it, but its quoted basis size for the
      circle (40) includes it. Smooth forms have a small Sobolev norm, so they lie
      close to the cut: on the circle, this direction carries the harmonic form.

    * Because products are expanded in finitely many eigenfunctions, G need not be
      positive definite and E a = nu G a may be ill-posed. We solve the equivalent
      problem G a = mu G^1 a with G^1 = G + E, which is positive definite on the
      chosen basis, and recover nu = 1 / mu - 1. Solutions with mu <= 0 have a
      negative squared norm, so they do not represent any form and are discarded.
    """
    n_frame = grammian.shape[0]
    if antisymmetric:
        grammian, energy = antisymmetrise(grammian), antisymmetrise(energy)
    gram_matrix = _as_symmetric_matrix(grammian)
    sobolev_matrix = gram_matrix + _as_symmetric_matrix(energy)

    # The frame is overcomplete, so G is singular. The leading eigenvectors of the
    # Sobolev Grammian G^1 give a basis of the forms that the frame can represent.
    sobolev_norms, vectors = eigh(sobolev_matrix)
    sobolev_norms, vectors = sobolev_norms[::-1], vectors[:, ::-1]
    n_basis = np.count_nonzero(sobolev_norms > tolerance * sobolev_norms[0]) + 1
    # Rounding can leave no positive direction below the cut.
    n_basis = min(n_basis, np.count_nonzero(sobolev_norms > 1e-12 * sobolev_norms[0]))

    # Scaled to unit Sobolev norm, the basis turns G a = mu G^1 a into B a = mu a.
    basis = vectors[:, :n_basis] / np.sqrt(sobolev_norms[:n_basis])
    mu, coordinates = eigh(basis.T @ gram_matrix @ basis)
    mu, coordinates = mu[mu > 0], coordinates[:, mu > 0]

    eigenvalues = 1 / mu - 1
    coordinates = coordinates / np.sqrt(mu)  # mu is the squared Hodge norm
    order = np.argsort(np.abs(eigenvalues))
    eigenforms = (basis @ coordinates[:, order]).T.reshape(-1, n_frame, n_frame)

    if antisymmetric:
        # sum_ij a_ij (b^ij - b^ji) = sum_ij (a_ij - a_ji) b^ij
        eigenforms = eigenforms - eigenforms.transpose(0, 2, 1)
    return OneFormSpectrum(eigenvalues[order], eigenforms)


def _as_symmetric_matrix(tensor):
    """Flatten (i, j, k, l) to a matrix with rows (i, j) and columns (k, l)."""
    size = tensor.shape[0] * tensor.shape[1]
    matrix = tensor.reshape(size, size)
    return (matrix + matrix.T) / 2
