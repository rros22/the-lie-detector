"""Inner products of k-forms of any degree (Appendix B.2, Table 4).

A frame element is given by a multi-index I = (i_0, i_1, ..., i_k):

    b^I = phi_{i_0} d(phi_{i_1}) ^ ... ^ d(phi_{i_k}).

The paper has no closed formula for the codifferential of a k-form with k > 1, so
only the Hodge inner product and the energy of the exterior derivative are given.
"""

from itertools import permutations

import numpy as np


def k_form_inner_product(calculus, I, J):
    """Hodge inner product <b^I, b^J> of two frame elements of the same degree.

    It is the integral of phi_{i_0} phi_{j_0} det[grad(phi_{i_q}) . grad(phi_{j_r})].
    """
    if len(I) != len(J):
        raise ValueError("The two forms must have the same degree.")

    phi = np.eye(calculus.basis.size)  # row i: coefficients of phi_i
    left, right = I[1:], J[1:]

    # Leibniz expansion of the determinant; each term is a product of functions.
    determinant = np.zeros(calculus.basis.size)
    for order in permutations(range(len(right))):
        term = phi[0]
        for i, r in zip(left, order):
            term = calculus.multiply(term, calculus.metric(phi[i], phi[right[r]]))
        determinant += _sign(order) * term

    return calculus.multiply(phi[I[0]], phi[J[0]]) @ determinant


def exterior_derivative_inner_product(calculus, I, J):
    """<d b^I, d b^J>, using d b^I = 1 d(phi_{i_0}) ^ ... ^ d(phi_{i_k}) and phi_0 = 1."""
    return k_form_inner_product(calculus, (0, *I), (0, *J))


def _sign(order):
    """Sign of a permutation: +1 if it has an even number of inversions, else -1."""
    inversions = sum(
        order[a] > order[b] for a in range(len(order)) for b in range(a + 1, len(order))
    )
    return -1 if inversions % 2 else 1
