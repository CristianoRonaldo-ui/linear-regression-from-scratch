"""Z-score feature scaling, written from scratch."""


class StandardScaler:
    """Rescale each feature to mean 0 and standard deviation 1.

    The statistics are learned from the training data only (fit), then the
    same transformation is applied to any data, including the test set.
    """

    def __init__(self):
        self.means = None
        self.stds = None

    def fit(self, xs):
        if not xs:
            raise ValueError("Cannot fit on empty data")
        n = len(xs)
        n_features = len(xs[0])
        self.means = []
        self.stds = []
        for j in range(n_features):
            column = [row[j] for row in xs]
            mean = sum(column) / n
            variance = sum((v - mean) ** 2 for v in column) / n
            std = variance ** 0.5
            self.means.append(mean)
            self.stds.append(std if std > 0 else 1.0)
        return self

    def transform(self, xs):
        if self.means is None:
            raise ValueError("Call fit() before transform()")
        return [
            [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]
            for row in xs
        ]

    def fit_transform(self, xs):
        return self.fit(xs).transform(xs)
