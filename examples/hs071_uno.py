"""Hock-Schittkowski problem 71 with Uno, through unopy.

    kktone run -- python examples/hs071_uno.py [preset] [--infeasible]

``preset`` is a Uno preset such as ``ipopt``, ``filtersqp`` or ``filterslp``
(default ``filtersqp``). ``--infeasible`` raises every lower bound to 4, so the
sum of squares is at least 64 but must equal 40, and Uno cannot succeed.
"""

import sys

import numpy as np
import unopy

args = [a for a in sys.argv[1:] if a != "--infeasible"]
preset = args[0] if args else "filtersqp"
LOWER = 4.0 if "--infeasible" in sys.argv[1:] else 1.0

model = unopy.Model(
    unopy.PROBLEM_NONLINEAR, 4, np.full(4, LOWER), np.full(4, 5.0), unopy.ZERO_BASED_INDEXING
)


def objective(x):
    return x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]


def gradient(x, out):
    s = x[0] + x[1] + x[2]
    out[:] = [x[0] * x[3] + x[3] * s, x[0] * x[3], x[0] * x[3] + 1.0, x[0] * s]


def constraints(x, out):
    out[:] = [np.prod(x), x @ x]


def jacobian(x, out):
    out[:4] = np.prod(x) / x
    out[4:] = 2.0 * x


J_ROWS = np.array([0, 0, 0, 0, 1, 1, 1, 1])
J_COLS = np.array([0, 1, 2, 3, 0, 1, 2, 3])
H_ROWS, H_COLS = np.tril_indices(4)


def hessian(x, sigma, y, out):
    H = sigma * np.array(
        [
            [2 * x[3], 0, 0, 0],
            [x[3], 0, 0, 0],
            [x[3], 0, 0, 0],
            [2 * x[0] + x[1] + x[2], x[0], x[0], 0],
        ]
    )
    # The product constraint's Hessian: d2(x0 x1 x2 x3)/dxi dxj = prod of the other two.
    P = np.zeros((4, 4))
    for i in range(4):
        for j in range(i):
            P[i, j] = np.prod([x[k] for k in range(4) if k not in (i, j)])
    # Uno's Lagrangian is sigma*f - y^T c.
    H -= y[0] * P + y[1] * 2.0 * np.eye(4)
    out[:] = H[H_ROWS, H_COLS]


model.set_objective(unopy.MINIMIZE, objective, gradient)
model.set_constraints(
    2, constraints, np.array([25.0, 40.0]), np.array([1e20, 40.0]), 8, J_ROWS, J_COLS, jacobian
)
model.set_lagrangian_hessian(10, unopy.LOWER_TRIANGLE, H_ROWS, H_COLS, hessian)
model.set_initial_primal_iterate(np.clip([1.0, 5.0, 5.0, 1.0], LOWER, 5.0))

solver = unopy.UnoSolver()
solver.set_preset(preset)
# Print the step lengths and trial counts, which kktone's clicks follow.
solver.set_option("print_extended_statistics", True)
result = solver.optimize(model)
print("x =", np.asarray(result.primal_solution))
