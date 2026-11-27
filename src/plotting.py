"""Save charts of the training data, fitted line, and loss curve."""

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt


def plot_fit(xs, ys, model, path):
    """Save a scatter plot of the data with the learned regression line."""
    x_min, x_max = min(xs), max(xs)
    line_xs = [x_min, x_max]
    line_ys = model.predict(line_xs)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, label="Data")
    ax.plot(line_xs, line_ys, color="red",
            label=f"y = {model.weight:.2f}x + {model.bias:.2f}")
    ax.set_xlabel("Hours studied")
    ax.set_ylabel("Exam score")
    ax.set_title("Linear Regression Fit")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
