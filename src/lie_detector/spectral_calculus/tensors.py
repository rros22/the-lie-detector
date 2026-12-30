"""Closed-form SEC tensors for the frame of 1-forms b^ij = phi_i d(phi_j).

The formulas are those of Table 3 and Appendix B.1 of the paper. All of them are
built from two ingredients: the eigenvalues lambda_s and the structure constants
c_ijs = <phi_i phi_j, phi_s>. Every four-index tensor has shape (M, M, M, M),
and its entry [i, j, k, l] pairs b^ij with b^kl.

In the code, ``c`` has shape (M, M, K): the frame uses the first M eigenfunctions,
while their products are expanded in all K >= M of them.
"""

import numpy as np


def product_energy(c, eigenvalues, power):
    """c^p_ijkl = <Laplacian^p (phi_i phi_j), phi_k phi_l> = sum_s lambda_s^p c_ijs c_kls."""
    return np.einsum("ijs,s,kls->ijkl", c, eigenvalues**power, c, optimize=True)


def hodge_grammian(c, eigenvalues):
    """G_ijkl = <b^ij, b^kl> = <phi_i phi_k, grad phi_j . grad phi_l>.

    G_ijkl = [(lambda_j + lambda_l) c^0_ikjl - c^1_ikjl] / 2

    The indices of c^1 must be paired as (ik)(jl). Table 3 of the paper prints
    c^1_ijkl, but its Appendix B.1 and the authors' code use c^1_ikjl. The pairing
    of c^0 is only immaterial when K is infinite, so (ik)(jl) is used there too.
    """
    _, lam_j, _, lam_l = _eigenvalue_axes(c, eigenvalues)
    c0_ikjl = _pair_ik_jl(product_energy(c, eigenvalues, 0))
    c1_ikjl = _pair_ik_jl(product_energy(c, eigenvalues, 1))
    return ((lam_j + lam_l) * c0_ikjl - c1_ikjl) / 2


def dirichlet_energy(c, eigenvalues):
    """E_ijkl = <b^ij, Laplacian_1 b^kl> = <d b^ij, d b^kl> + <delta b^ij, delta b^kl>.

    E_ijkl = [ (lambda_i + lambda_j + lambda_k + lambda_l) (c^1_iljk - c^1_ikjl)
             + (lambda_j + lambda_l - lambda_i - lambda_k) c^1_ijkl
             + c^2_ijkl + c^2_ikjl - c^2_iljk ] / 4

    The terms in c^0 cancel analytically and have been dropped.
    """
    lam_i, lam_j, lam_k, lam_l = _eigenvalue_axes(c, eigenvalues)
    c1 = product_energy(c, eigenvalues, 1)
    c2 = product_energy(c, eigenvalues, 2)
    return (
        (lam_i + lam_j + lam_k + lam_l) * (_pair_il_jk(c1) - _pair_ik_jl(c1))
        + (lam_j + lam_l - lam_i - lam_k) * c1
        + c2 + _pair_ik_jl(c2) - _pair_il_jk(c2)
    ) / 4


def codifferential_energy(c, eigenvalues):
    """<delta b^ij, delta b^kl>: the part of E due to the divergence."""
    delta = codifferential(c, eigenvalues)
    return np.einsum("ijs,kls->ijkl", delta, delta, optimize=True)


def exterior_energy(c, eigenvalues):
    """<d b^ij, d b^kl>: the part of E due to the curl.

    Since d b^ij = d phi_i ^ d phi_j, this is the integral of a 2x2 determinant,
    F_ikjl - F_iljk with F_ijkl = <grad phi_i . grad phi_j, grad phi_k . grad phi_l>.
    """
    metric = metric_coefficients(c, eigenvalues)
    f = np.einsum("ijs,kls->ijkl", metric, metric, optimize=True)
    return _pair_ik_jl(f) - _pair_il_jk(f)


def metric_coefficients(c, eigenvalues):
    """<grad phi_i . grad phi_j, phi_s> = (lambda_i + lambda_j - lambda_s) c_ijs / 2."""
    lam_i, lam_j, lam_s = _three_axes(c, eigenvalues)
    return (lam_i + lam_j - lam_s) * c / 2


def codifferential(c, eigenvalues):
    """<delta b^ij, phi_s> = (lambda_s + lambda_j - lambda_i) c_ijs / 2.

    Follows from delta(f dh) = [Laplacian(f h) + f Laplacian(h) - h Laplacian(f)] / 2.
    """
    lam_i, lam_j, lam_s = _three_axes(c, eigenvalues)
    return (lam_s + lam_j - lam_i) * c / 2


def antisymmetrise(tensor):
    """Tensor for the antisymmetric frame b^ij - b^ji, given that for b^ij.

    T_hat_ijkl = T_ijkl + T_jilk - T_jikl - T_ijlk
    """
    tensor = tensor - tensor.transpose(1, 0, 2, 3)
    return tensor - tensor.transpose(0, 1, 3, 2)


# ----------------------------------------------------------------------------
# Index helpers
# ----------------------------------------------------------------------------

def _pair_ik_jl(tensor):
    """Return T with T_ijkl = tensor_ikjl."""
    return np.einsum("ikjl->ijkl", tensor)


def _pair_il_jk(tensor):
    """Return T with T_ijkl = tensor_iljk."""
    return np.einsum("iljk->ijkl", tensor)


def _eigenvalue_axes(c, eigenvalues):
    """lambda_i, lambda_j, lambda_k, lambda_l, ready to broadcast to (M, M, M, M)."""
    lam = eigenvalues[: c.shape[0]]
    return (
        lam[:, None, None, None],
        lam[None, :, None, None],
        lam[None, None, :, None],
        lam[None, None, None, :],
    )


def _three_axes(c, eigenvalues):
    """lambda_i, lambda_j, lambda_s, ready to broadcast to (M, M, K)."""
    lam = eigenvalues[: c.shape[0]]
    return lam[:, None, None], lam[None, :, None], eigenvalues[None, None, :]
