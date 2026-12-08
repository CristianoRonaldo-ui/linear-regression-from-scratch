import pytest

from scaling import StandardScaler


def test_fit_transform_gives_mean_zero_std_one():
    xs = [[1, 100], [2, 200], [3, 300], [4, 400]]
    scaled = StandardScaler().fit_transform(xs)
    for j in range(2):
        column = [row[j] for row in scaled]
        mean = sum(column) / len(column)
        std = (sum((v - mean) ** 2 for v in column) / len(column)) ** 0.5
        assert mean == pytest.approx(0.0)
        assert std == pytest.approx(1.0)


def test_transform_uses_training_statistics():
    scaler = StandardScaler().fit([[0.0], [10.0]])  # mean 5, std 5
    assert scaler.transform([[20.0]]) == [[pytest.approx(3.0)]]


def test_constant_column_does_not_crash():
    scaled = StandardScaler().fit_transform([[7, 1], [7, 2]])
    assert [row[0] for row in scaled] == [0.0, 0.0]


def test_transform_before_fit_raises():
    with pytest.raises(ValueError):
        StandardScaler().transform([[1.0]])
