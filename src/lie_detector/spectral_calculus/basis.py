"""The eigenbasis of the Laplacian on functions: the only input the SEC needs."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LaplacianBasis:
    """Eigenvalues and eigenfunctions of the (positive) Laplacian on N points.

    The basis usually comes from :func:`diffusion_maps`, but it can also be
    filled with analytic eigenfunctions, which is how the formulas are tested.

    Attributes
    ----------
    eigenfunctions : array (N, K)
        Column ``k`` holds the values of phi_k at the data points.
    eigenvalues : array (K,)
        0 = lambda_0 <= lambda_1 <= ...
    weights : array (N,)
        Quadrature weights of the Riemannian measure, normalised to sum to one.
        They are the diagonal of the matrix D in the paper, up to a constant.

    With this normalisation the basis is orthonormal, ``Phi.T @ D @ Phi = I``,
    and the first eigenfunction is the constant 1.
    """

    eigenfunctions: np.ndarray
    eigenvalues: np.ndarray
    weights: np.ndarray

    @property
    def n_points(self) -> int:
        return self.eigenfunctions.shape[0]

    @property
    def size(self) -> int:
        """Number of eigenfunctions, K."""
        return self.eigenfunctions.shape[1]

    def leading(self, size):
        """The basis formed by the first ``size`` eigenfunctions."""
        return LaplacianBasis(
            self.eigenfunctions[:, :size], self.eigenvalues[:size], self.weights
        )

    def coefficients(self, values):
        """Generalised Fourier transform: f_hat_k = <phi_k, f>.

        ``values`` has shape (N,) for one function, or (N, m) for m functions
        stored as columns (for instance, the coordinates of the data points).
        """
        return (self.eigenfunctions * self.weights[:, None]).T @ values

    def values(self, coefficients):
        """Inverse transform: f(x) = sum_k f_hat_k phi_k(x).

        Fewer than K coefficients may be given; the rest are taken to be zero.
        """
        coefficients = np.asarray(coefficients)
        return self.eigenfunctions[:, : len(coefficients)] @ coefficients

    def inner_product(self, f, h):
        """L2 inner product of two real functions given by their values."""
        return np.sum(self.weights * f * h)

    def triple_products(self):
        """Structure constants of multiplication, c_ijk = <phi_i phi_j, phi_k>.

        Returns an array (K, K, K), fully symmetric in its three indices.
        """
        phi = self.eigenfunctions
        weighted = phi * self.weights[:, None]
        return np.stack([(weighted * phi[:, [i]]).T @ phi for i in range(self.size)])
