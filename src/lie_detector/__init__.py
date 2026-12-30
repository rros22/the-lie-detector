"""The Lie detector: symmetries of differential equations, from samples of their solutions.

    lie_detector.normal_fields       normals and tangent spaces of the manifold formed by the data
    lie_detector.symmetries          point symmetries, in a dictionary of functions
    lie_detector.jets                jet spaces and the prolongation of vector fields
    lie_detector.null_space          the linear problem, and how its solutions are read
    lie_detector.data                samples of solutions, from arrays or from a CSV file
    lie_detector.derivatives         derivatives estimated from samples
    lie_detector.datasets            the data of the examples
    lie_detector.spectral_calculus   copy of spectral-exterior-calculus, see its README
"""

from .data import Trajectories

__all__ = ["Trajectories"]
