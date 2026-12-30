"""Spectral exterior calculus (SEC), an independent implementation by Ramon Ros.

A data-driven exterior calculus built only from the eigenvalues and eigenfunctions of the
Laplacian on functions. The method is due to Berry and Giannakis:

    T. Berry and D. Giannakis, "Spectral exterior calculus",
    Comm. Pure Appl. Math. 73 (2020), arXiv:1802.01209.

The typical workflow has three steps:

    basis    = diffusion_maps(points, n_eigenfunctions=100, bandwidth=0.1)
    calculus = SpectralExteriorCalculus(basis, n_frame=20)
    spectrum = calculus.one_laplacian()
"""

from .basis import LaplacianBasis
from .calculus import SpectralExteriorCalculus
from .diffusion_maps import diffusion_maps, suggest_bandwidth
from .one_laplacian import OneFormSpectrum

__all__ = [
    "LaplacianBasis", "OneFormSpectrum", "SpectralExteriorCalculus", "diffusion_maps",
    "suggest_bandwidth",
]
