import random

import pytest

from linear_regression import LinearRegression
from normal_equation import fit_normal_equation, solve_linear_system


def test_solves_simple_system():
    # 2x + y = 5 and x + 3y = 10  ->  x = 1, y = 3
    assert solve_linear_system([[2, 1], [1, 3]], [5, 10]) == [
        pytest.approx(1.0),
        pytest.approx(3.0),
    ]


def test_pivoting_handles_zero_on_diagonal():
    # Without row swapping this would divide by zero on the first step.
    assert solve_linear_system([[0, 1], [1, 0]], [2, 3]) == [
        pytest.approx(3.0),
        pytest.approx(2.0),
    ]


def test_dependent_features_raise():
    xs = [[1, 2], [2, 4], [3, 6]]  # second feature is exactly 2 * first
    with pytest.raises(ValueError):
        fit_normal_equation(xs, [1, 2, 3])


def test_gradient_descent_matches_closed_form_on_noisy_data():
    rng = random.Random(0)
    xs = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(50)]
    ys = [1.5 * a - 0.5 * b + 2 + rng.gauss(0, 0.3) for a, b in xs]

    exact_weights, exact_bias = fit_normal_equation(xs, ys)
    model = LinearRegression(learning_rate=0.1, epochs=3000).fit(xs, ys)

    for gd_w, exact_w in zip(model.weights, exact_weights):
        assert gd_w == pytest.approx(exact_w, abs=1e-6)
    assert model.bias == pytest.approx(exact_bias, abs=1e-6)
