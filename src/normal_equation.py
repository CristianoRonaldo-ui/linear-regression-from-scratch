"""Closed-form least squares (normal equation), written from scratch.

Used as a reference answer to check that gradient descent converges
to the true optimum.
"""


def solve_linear_system(a, b):
    """Solve a @ x = b with Gaussian elimination and partial pivoting.

    `a` is a square matrix (a list of rows) and `b` is a list.
    The inputs are not modified.
    """
    n = len(a)
    # Augmented matrix [a | b], copied so the caller's data stays untouched.
    m = [list(map(float, row)) + [float(b[i])] for i, row in enumerate(a)]

    for col in range(n):
        # Partial pivoting: move the row with the largest value in this column up.
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("Matrix is singular; features may be linearly dependent")
        m[col], m[pivot] = m[pivot], m[col]

        # Eliminate this column from every row below the pivot.
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]

    # Back substitution, from the last row up.
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        known = sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = (m[r][n] - known) / m[r][r]
    return x


def fit_normal_equation(xs, ys):
    """Return (weights, bias) that minimize MSE by solving (X^T X) w = X^T y."""
    rows = [[1.0] + [float(v) for v in x] for x in xs]  # leading 1 for the bias
    k = len(rows[0])
    xtx = [[sum(row[i] * row[j] for row in rows) for j in range(k)] for i in range(k)]
    xty = [sum(row[i] * y for row, y in zip(rows, ys)) for i in range(k)]
    solution = solve_linear_system(xtx, xty)
    return solution[1:], solution[0]
