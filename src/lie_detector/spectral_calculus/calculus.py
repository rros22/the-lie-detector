"""The spectral exterior calculus: functions, vector fields and 1-forms."""

from functools import cached_property

import numpy as np

from . import tensors
from .basis import LaplacianBasis
from .one_laplacian import OneFormSpectrum, solve_one_laplacian


class SpectralExteriorCalculus:
    """Exterior calculus on a data set, built from its Laplacian eigenbasis.

    Objects are represented by plain arrays:

    * A function f is the vector of its Fourier coefficients f_hat_k = <phi_k, f>.
      ``calculus.basis`` converts to and from values at the data points.
    * A vector field v is the (M, M) array of its frame coefficients v^ij,
      with v = sum_ij v^ij phi_i grad(phi_j).
    * A 1-form w is the (M, M) array of its frame coefficients w_ij,
      with w = sum_ij w_ij phi_i d(phi_j).

    The metric identifies d(phi_j) with grad(phi_j), so a 1-form and its dual vector
    field have the same coefficients: the musical isomorphisms are the identity.

    Parameters
    ----------
    basis : LaplacianBasis
        K eigenfunctions, all used to expand products of functions.
    n_frame : int
        M <= K, the number of eigenfunctions used in the frame.
        The paper uses K = 100 and M = 20 throughout.
    """

    def __init__(self, basis: LaplacianBasis, n_frame: int = 20):
        if n_frame > basis.size:
            raise ValueError(f"n_frame={n_frame} exceeds the basis size {basis.size}.")
        self.basis = basis
        self.n_frame = n_frame
        self.eigenvalues = basis.eigenvalues

    # ------------------------------------------------------------------
    # Tensors
    # ------------------------------------------------------------------

    @cached_property
    def triple_products(self):
        """c_ijk = <phi_i phi_j, phi_k>, shape (K, K, K)."""
        return self.basis.triple_products()

    @property
    def _frame_products(self):
        """c_ijk restricted to i, j < M, shape (M, M, K)."""
        return self.triple_products[: self.n_frame, : self.n_frame, :]

    @cached_property
    def grammian(self):
        """Hodge Grammian G_ijkl = <b^ij, b^kl>, shape (M, M, M, M)."""
        return tensors.hodge_grammian(self._frame_products, self.eigenvalues)

    @cached_property
    def energy(self):
        """Dirichlet energy E_ijkl = <b^ij, Laplacian_1 b^kl>, shape (M, M, M, M)."""
        return tensors.dirichlet_energy(self._frame_products, self.eigenvalues)

    # ------------------------------------------------------------------
    # Functions
    # ------------------------------------------------------------------

    def multiply(self, f, h):
        """Pointwise product f h, projected onto the basis."""
        c = self.triple_products[: len(f), : len(h), :]
        return np.einsum("ijk,i,j->k", c, f, h, optimize=True)

    def laplacian(self, f):
        """Positive Laplacian, Laplacian(f) = -div(grad f)."""
        return self.eigenvalues[: len(f)] * f

    def metric(self, f, h):
        """Riemannian metric on gradients, grad(f) . grad(h), as a function.

        Uses the product rule
        grad(f) . grad(h) = [f Laplacian(h) + h Laplacian(f) - Laplacian(f h)] / 2.
        """
        return (
            self.multiply(f, self.laplacian(h))
            + self.multiply(self.laplacian(f), h)
            - self.laplacian(self.multiply(f, h))
        ) / 2

    # ------------------------------------------------------------------
    # Vector fields
    # ------------------------------------------------------------------

    def gradient(self, f):
        """grad(f) = sum_j f_hat_j phi_0 grad(phi_j), using that phi_0 = 1.

        Only the first M coefficients of f are used.
        """
        field = np.zeros((self.n_frame, self.n_frame))
        n = min(len(f), self.n_frame)
        field[0, :n] = f[:n]
        return field

    def operator_from_frame(self, field):
        """Matrix V_ij = <phi_i, v(phi_j)> of v acting on functions, shape (M, M)."""
        return np.einsum("ijkl,kl->ij", self.grammian, field)

    def frame_from_operator(self, operator, tolerance=1e-3):
        """Minimum-norm frame coefficients of a field given as an operator matrix.

        The Grammian is singular, so singular values below ``tolerance`` times the
        largest one are discarded in its pseudo-inverse.
        """
        size = self.n_frame**2
        inverse = np.linalg.pinv(
            self.grammian.reshape(size, size), rcond=tolerance, hermitian=True
        )
        return (inverse @ operator.reshape(size)).reshape(self.n_frame, self.n_frame)

    def derivative(self, field, f):
        """The function v(f) = v . grad(f).

        ``f`` may also be an array (K, m) of m functions. Only the first M
        coefficients of each function are used, and M are returned.
        """
        return self.operator_from_frame(field) @ f[: self.n_frame]

    def divergence(self, field):
        """div(v), as a function."""
        return -self.codifferential(field)

    def pushforward(self, field, points, truncated=False):
        """Arrows of a vector field in data space, shape (N, n).

        The components of the arrows are the derivatives v(F_a) of the coordinate
        functions F_a, which are the columns of ``points``. ``field`` may also be a
        stack (R, M, M) of fields, which gives (R, N, n).

        By default the coordinates are expanded in all K eigenfunctions. With
        ``truncated=True`` only the first M are used, X_hat V^T Phi^T, as in the
        paper. That is enough for direction plots, but M is small, and on a curved
        surface the arrows then leave the tangent plane.
        """
        if truncated:
            coordinates = self.basis.coefficients(points)[: self.n_frame]
            operator = np.einsum("ijkl,...kl->...ij", self.grammian, field)
            return self.basis.eigenfunctions[:, : self.n_frame] @ (operator @ coordinates)
        phi = self.basis.eigenfunctions[:, : self.n_frame]
        gradients = self.frame_gradients(points)
        return np.einsum("...ij,xi,xja->...xa", field, phi, gradients, optimize=True)

    def frame_gradients(self, points):
        """Arrows of grad(phi_j) for j < M, shape (N, M, n).

        Their components are grad(phi_j) . grad(F_a), given by the product rule.
        """
        basis, lam = self.basis, self.eigenvalues[:, None]
        phi, lam_j = basis.eigenfunctions[:, : self.n_frame], self.eigenvalues[: self.n_frame]
        coordinates = basis.coefficients(points)
        f, laplacian_f = basis.values(coordinates), basis.values(lam * coordinates)
        components = []
        for a in range(points.shape[1]):
            first = basis.coefficients(phi * (lam_j * f[:, [a]] + laplacian_f[:, [a]]))
            second = lam * basis.coefficients(phi * f[:, [a]])
            components.append(basis.values(first - second) / 2)
        return np.stack(components, axis=-1)

    # ------------------------------------------------------------------
    # 1-forms
    # ------------------------------------------------------------------

    def exterior_derivative(self, f):
        """The 1-form df. Its coefficients are those of grad(f)."""
        return self.gradient(f)

    def codifferential(self, form):
        """The function delta(w), the adjoint of d: <delta w, f> = <w, df>."""
        delta = tensors.codifferential(self._frame_products, self.eigenvalues)
        return np.einsum("ijs,ij->s", delta, form)

    def hodge_inner_product(self, form_a, form_b):
        """<a, b> for two 1-forms, or two vector fields."""
        return np.einsum("ij,ijkl,kl->", form_a, self.grammian, form_b, optimize=True)

    def dirichlet_form(self, form_a, form_b):
        """<a, Laplacian_1 b> = <da, db> + <delta a, delta b> for two 1-forms."""
        return np.einsum("ij,ijkl,kl->", form_a, self.energy, form_b, optimize=True)

    def one_laplacian(self, antisymmetric=True, tolerance=1e-3) -> OneFormSpectrum:
        """Eigenvalues and eigenforms of the Laplacian on 1-forms.

        See :func:`solve_one_laplacian` for the options.
        """
        return solve_one_laplacian(self.grammian, self.energy, antisymmetric, tolerance)
