"""Diffusion maps estimate of the Laplacian on functions (Section 2.1)."""

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import cdist

from .basis import LaplacianBasis


def diffusion_maps(points, n_eigenfunctions=100, bandwidth=None):
    """Estimate the leading Laplacian eigenfunctions from a point cloud.

    Parameters
    ----------
    points : array (N, n)
        One data point per row.
    n_eigenfunctions : int
        Number of eigenpairs to keep.
    bandwidth : float, optional
        Length scale h of the kernel exp(-|x - y|^2 / (4 h^2)). The paper writes
        epsilon = h^2. If omitted, :func:`suggest_bandwidth` is used.

    Returns
    -------
    LaplacianBasis
    """
    points = np.asarray(points, dtype=float)
    if bandwidth is None:
        bandwidth = suggest_bandwidth(points, n_eigenfunctions)

    kernel = np.exp(-cdist(points, points, "sqeuclidean") / (4 * bandwidth**2))

    # First normalisation, K_hat = Q^-1 K Q^-1: removes the sampling density.
    density = kernel.sum(axis=1)
    kernel /= density[:, None]
    kernel /= density[None, :]

    # Second normalisation. The Markov matrix P = D^-1 K_hat approximates the heat
    # semigroup exp(-h^2 Laplacian). It is similar to the symmetric matrix
    # S = D^-1/2 K_hat D^-1/2, whose eigenproblem is better behaved.
    degree = kernel.sum(axis=1)
    kernel /= np.sqrt(degree)[:, None]
    kernel /= np.sqrt(degree)[None, :]

    # A fixed starting vector makes the result reproducible.
    start = np.random.default_rng(0).standard_normal(len(points))
    heat_eigenvalues, vectors = eigsh(kernel, k=n_eigenfunctions, which="LA", v0=start)
    heat_eigenvalues, vectors = heat_eigenvalues[::-1], vectors[:, ::-1]
    if heat_eigenvalues[-1] <= 0:
        raise ValueError(
            "The kernel has fewer than n_eigenfunctions positive eigenvalues: "
            "reduce n_eigenfunctions or the bandwidth."
        )

    eigenvalues = -np.log(heat_eigenvalues) / bandwidth**2
    weights = degree / degree.sum()
    eigenfunctions = vectors / np.sqrt(weights)[:, None]

    # The sign of an eigenvector is arbitrary; make phi_0 = +1.
    eigenfunctions[:, 0] *= np.sign(eigenfunctions[0, 0])
    return LaplacianBasis(eigenfunctions, eigenvalues, weights)


def suggest_bandwidth(points, n_eigenfunctions=100):
    """Mean distance to the k-th nearest neighbour, with k = ceil(log K).

    This is the rule of thumb in the authors' code. It is only a starting point:
    the examples in the paper use hand-picked bandwidths.
    """
    k = int(np.ceil(np.log(n_eigenfunctions)))
    distances = cdist(points, points)
    return np.partition(distances, k, axis=1)[:, k].mean()
