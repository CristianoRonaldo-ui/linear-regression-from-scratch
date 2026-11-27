"""Evaluation metrics for regression models."""


def mean_squared_error(y_true, y_pred):
    """Return the average of the squared differences between predictions and actual values."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("Inputs must not be empty")

    total = 0.0
    for actual, predicted in zip(y_true, y_pred):
        error = predicted - actual
        total += error**2

    return total / len(y_true)


def r2_score(y_true, y_pred):
    """Return the coefficient of determination (R squared)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(y_true) == 0:
        raise ValueError("Inputs must not be empty")

    mean_true = sum(y_true) / len(y_true)

    residual_sum = 0.0
    total_sum = 0.0
    for actual, predicted in zip(y_true, y_pred):
        residual_sum += (actual - predicted) ** 2
        total_sum += (actual - mean_true) ** 2

    if total_sum == 0:
        raise ValueError("R squared is undefined when all true values are equal")

    return 1 - residual_sum / total_sum
