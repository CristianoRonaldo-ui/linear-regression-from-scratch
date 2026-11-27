"""Simple linear regression trained with gradient descent, written from scratch."""


class LinearRegression:
    """Fits a straight line y = weight * x + bias to one-feature data."""

    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight = 0.0
        self.bias = 0.0

    def predict_one(self, x):
        """Predict the target for a single input value."""
        return self.weight * x + self.bias

    def predict(self, xs):
        """Predict targets for a list of input values."""
        return [self.predict_one(x) for x in xs]
