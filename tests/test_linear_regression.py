import pytest
import random 
from linear_regression import LinearRegression
from normal_equation import fit_normal_equation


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


def make_noisy_data():
    rng = random.Random(0)
    xs = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(50)]
    ys = [1.5 * a - 0.5 * b + 2 + rng.gauss(0, 0.3) for a, b in xs]
    return xs, ys


def test_early_stopping_stops_before_max_epochs_and_still_converges():
    xs, ys = make_noisy_data()
    model = LinearRegression(learning_rate=0.1, epochs=100_000, tolerance=1e-12)
    model.fit(xs, ys)

    assert model.epochs_run < 100_000
    assert len(model.loss_history) == model.epochs_run

    exact_weights, exact_bias = fit_normal_equation(xs, ys)
    for gd_w, exact_w in zip(model.weights, exact_weights):
        assert gd_w == pytest.approx(exact_w, abs=1e-4)
    assert model.bias == pytest.approx(exact_bias, abs=1e-4)


def test_without_tolerance_runs_every_epoch():
    xs, ys = make_noisy_data()
    model = LinearRegression(learning_rate=0.1, epochs=500).fit(xs, ys)
    assert model.epochs_run == 500


def test_predict_before_fit_raises():
    with pytest.raises(ValueError):
        LinearRegression().predict([1, 2])


def test_predict_rejects_wrong_number_of_features():
    model = LinearRegression(epochs=10).fit([[1, 2], [2, 1], [3, 5]], [1, 2, 3])
    with pytest.raises(ValueError):
        model.predict_one([1])
