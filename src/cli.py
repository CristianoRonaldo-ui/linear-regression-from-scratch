"""Command-line interface: train a linear regression model on a CSV file."""

import argparse
import os
import sys

from data_loader import load_dataset, train_test_split
from linear_regression import LinearRegression
from metrics import mean_squared_error, r2_score
from plotting import plot_fit, plot_loss


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train a linear regression model with gradient descent."
    )
    parser.add_argument(
        "--data", default="data/study_hours.csv", help="path to a two-column CSV file"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.01, help="gradient descent step size"
    )
    parser.add_argument(
        "--epochs", type=int, default=5000, help="number of training passes"
    )
    parser.add_argument(
        "--predict", type=float, help="an x value to predict after training"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="save fit and loss charts to the images/ folder",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="fraction of samples held out for testing",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed for the train/test split"
    )
    return parser


def main():
    args = build_parser().parse_args()

    try:
        xs, ys = load_dataset(args.data)
        x_train, x_test, y_train, y_test = train_test_split(
            xs, ys, test_ratio=args.test_ratio, seed=args.seed
        )
    except FileNotFoundError:
        print(f"Error: file not found: {args.data}")
        sys.exit(1)
    except ValueError as error:
        print(f"Error: {error}")
        sys.exit(1)

    model = LinearRegression(learning_rate=args.learning_rate, epochs=args.epochs)
    try:
        model.fit(x_train, y_train)
    except OverflowError:
        print("Error: training diverged. Try a smaller --learning-rate.")
        sys.exit(1)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    print(f"Samples: {len(xs)} (train {len(x_train)}, test {len(x_test)})")
    print(f"Learning rate: {args.learning_rate}, epochs: {args.epochs}")
    print(f"Learned line: y = {model.weight:.2f} * x + {model.bias:.2f}")
    print(
        f"Train MSE: {mean_squared_error(y_train, train_pred):.2f}  "
        f"R^2: {r2_score(y_train, train_pred):.4f}"
    )
    print(
        f"Test  MSE: {mean_squared_error(y_test, test_pred):.2f}  "
        f"R^2: {r2_score(y_test, test_pred):.4f}"
    )

    if args.predict is not None:
        print(
            f"Prediction for x = {args.predict}: {model.predict_one(args.predict):.2f}"
        )

    if args.plot:
        os.makedirs("images", exist_ok=True)
        plot_fit(xs, ys, model, "images/fit.png")
        plot_loss(model.loss_history, "images/loss.png")
        print("Saved charts: images/fit.png, images/loss.png")


if __name__ == "__main__":
    main()
