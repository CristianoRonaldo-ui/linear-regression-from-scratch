"""Load a two-column numeric CSV file into feature and target lists."""

import random
import csv


def load_dataset(path):
    """Read a CSV with a header row and two numeric columns.

    Returns a tuple (xs, ys) where xs is the first column
    and ys is the second column, both as lists of floats.
    """
    xs = []
    ys = []

    with open(path, newline="") as file:
        reader = csv.reader(file)
        next(reader)  # skip the header row

        for line_number, row in enumerate(reader, start=2):
            if len(row) != 2:
                raise ValueError(
                    f"Line {line_number}: expected 2 columns, got {len(row)}"
                )
            try:
                xs.append(float(row[0]))
                ys.append(float(row[1]))
            except ValueError:
                raise ValueError(
                    f"Line {line_number}: values must be numbers, got {row}"
                )


def load_features(path, target=None, skip=("",)):
    """Read a CSV with a header row and any number of numeric columns.

    Returns (feature_names, xs, ys), where each item of xs is a list of
    feature values for one sample. The target defaults to the last column.
    Columns whose name is in `skip` (e.g. an unnamed index) are ignored.
    """
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError("Dataset is empty")
        header = [name.strip() for name in header]

        if target is None:
            target = header[-1]
        if target not in header:
            raise ValueError(f"Target column '{target}' not found in header")
        target_idx = header.index(target)

        feature_idx = [
            i for i, name in enumerate(header) if i != target_idx and name not in skip
        ]
        feature_names = [header[i] for i in feature_idx]

        xs, ys = [], []
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"Line {line_no}: expected {len(header)} columns, got {len(row)}"
                )
            try:
                xs.append([float(row[i]) for i in feature_idx])
                ys.append(float(row[target_idx]))
            except ValueError:
                raise ValueError(f"Line {line_no}: non-numeric value") from None

    if not xs:
        raise ValueError("Dataset has no data rows")
    return feature_names, xs, ys

    if len(xs) == 0:
        raise ValueError("Dataset is empty")

    return xs, ys


def train_test_split(xs, ys, test_ratio=0.2, seed=42):
    """Shuffle the data and split it into train and test sets.

    Works for any kind of x (a single number or a list of features),
    because we shuffle the indices instead of the values themselves.
    """
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have the same length")
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1")

    indices = list(range(len(xs)))
    random.Random(seed).shuffle(indices)

    test_size = max(1, round(len(xs) * test_ratio))
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]

    x_train = [xs[i] for i in train_idx]
    y_train = [ys[i] for i in train_idx]
    x_test = [xs[i] for i in test_idx]
    y_test = [ys[i] for i in test_idx]
    return x_train, x_test, y_train, y_test
