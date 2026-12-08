import pytest

from linear_regression import LinearRegression


def test_learns_perfect_line():
    xs = [0, 1, 2, 3, 4]
    ys = [1, 3, 5, 7, 9]  # y = 2x + 1

    model = LinearRegression().fit(xs, ys)

    assert model.weight == pytest.approx(2.0, abs=0.01)
    assert model.bias == pytest.approx(1.0, abs=0.01)


def test_predict_after_fit():
    model = LinearRegression().fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])

    predictions = model.predict([5, 10])

    assert predictions == pytest.approx([11.0, 21.0], abs=0.05)


def test_loss_decreases_during_training():
    model = LinearRegression(epochs=100).fit([0, 1, 2, 3, 4], [1, 3, 5, 7, 9])

    assert len(model.loss_history) == 100
    assert model.loss_history[-1] < model.loss_history[0]


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        LinearRegression().fit([1, 2, 3], [1, 2])


def test_fit_rejects_empty_data():
    with pytest.raises(ValueError):
        LinearRegression().fit([], [])


def test_fits_two_features_exactly():
    # Data generated from y = 2*x1 - 3*x2 + 5, so the answer is known.
    xs = [[0, 1], [1, 0], [2, 3], [3, 1], [4, 2], [1, 4]]
    ys = [2 * a - 3 * b + 5 for a, b in xs]

    model = LinearRegression(learning_rate=0.05, epochs=5000).fit(xs, ys)

    assert model.weights == [
        pytest.approx(2.0, abs=1e-6),
        pytest.approx(-3.0, abs=1e-6),
    ]
    assert model.bias == pytest.approx(5.0, abs=1e-6)
    assert model.loss_history[-1] < model.loss_history[0]
