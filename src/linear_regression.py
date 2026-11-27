"""Simple linear regression trained with gradient descent, written from scratch."""


class LinearRegression:
    """Fits a straight line y = weight * x + bias to one-feature data."""

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight = 0.0
        self.bias = 0.0
        self.loss_history = []

    def predict_one(self, x):
        """Predict the target for a single input value."""
        return self.weight * x + self.bias

    def predict(self, xs):
        """Predict targets for a list of input values."""
        return [self.predict_one(x) for x in xs]

    def fit(self, xs, ys):
        """Learn weight and bias from data using batch gradient descent."""
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have the same length")
        if len(xs) == 0:
            raise ValueError("Cannot fit on empty data")

        n = len(xs)
        self.weight = 0.0
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):
            weight_gradient = 0.0
            bias_gradient = 0.0
            loss = 0.0

            for x, y in zip(xs, ys):
                error = self.predict_one(x) - y
                weight_gradient += 2 * error * x
                bias_gradient += 2 * error
                loss += error**2

            self.weight -= self.learning_rate * weight_gradient / n
            self.bias -= self.learning_rate * bias_gradient / n
            self.loss_history.append(loss / n)

        return self
