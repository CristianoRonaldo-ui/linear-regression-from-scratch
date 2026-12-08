"""Linear regression trained with batch gradient descent, written from scratch

Supports any number of features. A single feature can be passed as plain
numbers (e.g. [1.0, 2.0]) or as one-item lists (e.g. [[1.0], [2.0]])
"""


def _as_row(x):
    """Turn a single number into a one-feature row; leave lists as rows"""
    if isinstance(x, (int, float)):
        return [float(x)]
    return [float(v) for v in x]


class LinearRegression:
    def __init__(self, learning_rate=0.01, epochs=5000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.loss_history = []

    @property
    def weight(self):
        """Single-feature shortcut, kept so older code keeps working."""
        if len(self.weights) != 1:
            raise AttributeError("weight is only defined for one feature; use weights")
        return self.weights[0]

    def predict_one(self, x):
        row = _as_row(x)
        return sum(w * v for w, v in zip(self.weights, row)) + self.bias

    def predict(self, xs):
        return [self.predict_one(x) for x in xs]

    def fit(self, xs, ys):
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have the same length")
        if len(xs) == 0:
            raise ValueError("Cannot fit on empty data")

        rows = [_as_row(x) for x in xs]
        n = len(rows)
        n_features = len(rows[0])

        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            errors = [self.predict_one(row) - y for row, y in zip(rows, ys)]

            grad_w = [
                (2 / n) * sum(e * row[j] for e, row in zip(errors, rows))
                for j in range(n_features)
            ]
            grad_b = (2 / n) * sum(errors)

            for j in range(n_features):
                self.weights[j] -= self.learning_rate * grad_w[j]
            self.bias -= self.learning_rate * grad_b

            self.loss_history.append(sum(e ** 2 for e in errors) / n)

        return self
