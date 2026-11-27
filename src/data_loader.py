"""Load a two-column numeric CSV file into feature and target lists."""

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
                raise ValueError(f"Line {line_number}: expected 2 columns, got {len(row)}")
            try:
                xs.append(float(row[0]))
                ys.append(float(row[1]))
            except ValueError:
                raise ValueError(f"Line {line_number}: values must be numbers, got {row}")

    if len(xs) == 0:
        raise ValueError("Dataset is empty")

    return xs, ys
