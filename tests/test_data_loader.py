import pytest

from data_loader import train_test_split


def make_data():
    xs = list(range(10))
    ys = [x * 10 for x in xs]
    return xs, ys


def test_split_sizes():
    xs, ys = make_data()
    x_train, x_test, y_train, y_test = train_test_split(xs, ys, test_ratio=0.2)
    assert len(x_train) == 8 and len(y_train) == 8
    assert len(x_test) == 2 and len(y_test) == 2


def test_split_keeps_pairs_and_loses_nothing():
    xs, ys = make_data()
    x_train, x_test, y_train, y_test = train_test_split(xs, ys)
    for x, y in zip(x_train + x_test, y_train + y_test):
        assert y == x * 10
    assert sorted(x_train + x_test) == xs


def test_same_seed_gives_same_split():
    xs, ys = make_data()
    assert train_test_split(xs, ys, seed=7) == train_test_split(xs, ys, seed=7)


def test_invalid_ratio_raises():
    xs, ys = make_data()
    with pytest.raises(ValueError):
        train_test_split(xs, ys, test_ratio=1.5)
