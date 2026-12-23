"""Hock-Schittkowski problem 71 with IPOPT, through cyipopt.

kktone run -- python examples/hs071_ipopt.py
"""

import cyipopt
import numpy as np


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
    lb=np.ones(4),
    ub=np.full(4, 5.0),
    cl=np.array([25.0, 40.0]),
    cu=np.array([2.0e19, 40.0]),
)
nlp.add_option("hessian_approximation", "limited-memory")
nlp.add_option("tol", 1e-9)
x, info = nlp.solve(np.array([1.0, 5.0, 5.0, 1.0]))
print("x =", x)
