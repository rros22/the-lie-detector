"""Jet spaces and the prolongation of vector fields.

A point symmetry is a vector field X = sum_k xi_k d/dx_k + sum_a eta_a d/du_a, whose
coefficients depend on (x, u). Its action on the derivatives u_J follows from the
prolongation formula, with characteristic Q_a = eta_a - sum_k xi_k u_{a,k}:

    zeta_{a,J} = D_J Q_a + sum_k xi_k u_{a,J+k}.

Each coefficient is expanded in a dictionary of functions, so that X is a linear
combination of K fields. This module evaluates the prolongation of each of them.
"""

from itertools import combinations_with_replacement, product

import numpy as np
import sympy as sp


class JetSpace:
    """Coordinates (x, u, derivatives of u up to the given order).

    >>> JetSpace("x", "u", 1).names
    ['x', 'u', 'u_x']
    """

    def __init__(self, independent, dependent, order):
        self.independent = sp.symbols(independent.split())
        self.dependent = sp.symbols(dependent.split())
        self.order = order
        # Derivatives one order higher appear in the formula, and then cancel.
        self._derivative = {}
        for r in range(order + 2):
            for u, J in product(self.dependent, self._multi_indices(r)):
                name = f"{u}_{''.join(map(str, J))}" if J else str(u)
                self._derivative[u, J] = sp.Symbol(name)
        self.coordinates = self.independent + [
            s for (_, J), s in self._derivative.items() if len(J) <= order
        ]
        self.names = [str(s) for s in self.coordinates]

    def _multi_indices(self, length):
        return list(combinations_with_replacement(self.independent, length))

    def derivative(self, u, J):
        """The symbol u_J. The order of differentiation does not matter."""
        return self._derivative[u, tuple(sorted(J, key=self.independent.index))]

    def total_derivative(self, f, x):
        """D_x f, taking into account that u and its derivatives depend on x."""
        result = sp.diff(f, x)
        for (u, J), symbol in self._derivative.items():
            if len(J) <= self.order and f.has(symbol):
                result += sp.diff(f, symbol) * self.derivative(u, J + (x,))
        return result

    def prolong(self, field):
        """Components of the prolonged field, given {variable: coefficient}."""
        xi = {x: sp.sympify(field.get(x, 0)) for x in self.independent}
        components = [xi[x] for x in self.independent]
        for r in range(self.order + 1):
            for u, J in product(self.dependent, self._multi_indices(r)):
                zeta = sp.sympify(field.get(u, 0)) - sum(
                    xi[x] * self.derivative(u, (x,)) for x in self.independent
                )
                for x in J:
                    zeta = self.total_derivative(zeta, x)
                zeta += sum(xi[x] * self.derivative(u, J + (x,)) for x in self.independent)
                components.append(sp.expand(zeta))
        return components

    def dictionary(self, functions):
        """All prolonged fields psi_j d/dx_k and psi_j d/du_a, as numerical functions.

        ``functions`` are sympy expressions in (x, u). Returns a function which maps
        points (N, D) to an array (N, D, K). The K fields are ordered by component,
        and then by dictionary function.
        """
        variables = self.independent + self.dependent
        columns = [self.prolong({v: psi}) for v in variables for psi in functions]
        entries = [
            (d, k, expression)
            for k, column in enumerate(columns)
            for d, expression in enumerate(column)
            if expression != 0
        ]
        evaluate = sp.lambdify(self.coordinates, [e for _, _, e in entries], "numpy", cse=True)

        def fields(points):
            values = np.zeros((len(points), len(self.coordinates), len(columns)))
            for (d, k, _), value in zip(entries, evaluate(*points.T)):
                values[:, d, k] = value
            return values

        fields.labels = [f"{psi} d/d{v}" for v in variables for psi in functions]
        return fields


def monomials(variables, degree):
    """All monomials up to a total degree, starting from 1."""
    return [
        sp.Mul(*c) for r in range(degree + 1) for c in combinations_with_replacement(variables, r)
    ]
