"""Normal fields of the manifold formed by the data (thesis, Section 2.3).

    local.py      local PCA, generalised moving least squares (GMLS), and an implicit
                  equation fitted to the data; any dimension
    spectral.py   from the eigenfunctions of the Laplacian; surfaces with one normal
"""

from .local import equation_normals, gmls_normals, pca_normals, polynomial_library
from .spectral import angle_error, eigenform_normals, projector_normals, tangent_projector

__all__ = [
    "angle_error", "eigenform_normals", "equation_normals", "gmls_normals", "pca_normals",
    "polynomial_library", "projector_normals", "tangent_projector",
]
