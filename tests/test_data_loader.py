import pytest

from data_loader import load_features, train_test_split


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


def test_load_features_skips_unnamed_index(tmp_path):
    path = tmp_path / "ads.csv"
    path.write_text(",TV,radio,sales\n1,10,2,5\n2,20,4,9\n")
    names, xs, ys = load_features(path)
    assert names == ["TV", "radio"]
    assert xs == [[10.0, 2.0], [20.0, 4.0]]
    assert ys == [5.0, 9.0]


def test_load_features_reports_bad_line(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b,y\n1,2,3\n4,oops,6\n")
    with pytest.raises(ValueError, match="Line 3"):
        load_features(path)


def test_load_features_unknown_target(tmp_path):
    path = tmp_path / "ads.csv"
    path.write_text("a,y\n1,2\n")
    with pytest.raises(ValueError):
        load_features(path, target="sales")
