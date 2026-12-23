"""Hock-Schittkowski problem 71 with IPOPT, through cyipopt.

    kktone run -- python examples/hs071_ipopt.py [--infeasible]

``--infeasible`` raises every lower bound to 4, so the sum of squares is at
least 64 but must equal 40: IPOPT falls into its restoration phase and stops
at a point of local infeasibility.
"""

import sys

import cyipopt
import numpy as np

INFEASIBLE = "--infeasible" in sys.argv[1:]
LOWER = 4.0 if INFEASIBLE else 1.0


class HS071:
    def objective(self, x):
        return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]

    def gradient(self, x):
        return np.array(
            [
                x[0] * x[3] + x[3] * (x[0] + x[1] + x[2]),
                x[0] * x[3],
                x[0] * x[3] + 1.0,
                x[0] * (x[0] + x[1] + x[2]),
            ]
        )

    def constraints(self, x):
        return np.array([np.prod(x), x @ x])

    def jacobian(self, x):
        return np.concatenate([np.prod(x) / x, 2.0 * x])


nlp = cyipopt.Problem(
    n=4,
    m=2,
    problem_obj=HS071(),
    lb=np.full(4, LOWER),
    ub=np.full(4, 5.0),
    cl=np.array([25.0, 40.0]),
    cu=np.array([2.0e19, 40.0]),
)
nlp.add_option("hessian_approximation", "limited-memory")
nlp.add_option("tol", 1e-9)
x, info = nlp.solve(np.clip([1.0, 5.0, 5.0, 1.0], LOWER, 5.0))
print("x =", x)
