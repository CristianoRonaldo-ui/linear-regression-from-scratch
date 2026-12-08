"""Command-line interface: train a linear regression model on a CSV file."""

import argparse
import os
import sys

from data_loader import load_features, train_test_split
from linear_regression import LinearRegression
from metrics import mean_squared_error, r2_score
from normal_equation import fit_normal_equation
from plotting import plot_fit, plot_loss
from scaling import StandardScaler


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train a linear regression model with gradient descent."
    )
    parser.add_argument(
        "--data",
        default="data/advertising.csv",
        help="path to a CSV file with a header row",
    )
    parser.add_argument(
        "--target", default=None, help="column to predict (default: last column)"
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.01, help="gradient descent step size"
    )
    parser.add_argument(
        "--epochs", type=int, default=5000, help="number of training passes"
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
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="train on raw features (no z-score scaling)",
    )
    parser.add_argument(
        "--predict",
        type=float,
        nargs="+",
        help="feature values to predict, in column order",
    )
    parser.add_argument(
        "--plot", action="store_true", help="save charts to the images/ folder"
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="early stopping: stop when the loss improves by less than this",
    )
    return parser


def main():
    args = build_parser().parse_args()

    try:
        names, xs, ys = load_features(args.data, target=args.target)
        x_train, x_test, y_train, y_test = train_test_split(
            xs, ys, test_ratio=args.test_ratio, seed=args.seed
        )
    except FileNotFoundError:
        print(f"Error: file not found: {args.data}")
        sys.exit(1)
    except ValueError as error:
        print(f"Error: {error}")
        sys.exit(1)

    scaler = None
    if not args.no_scale:
        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)

    model = LinearRegression(
            learning_rate=args.learning_rate, epochs=args.epochs, tolerance=args.tol
        )

    try:
        model.fit(x_train, y_train)
    except OverflowError:
        print("Error: training diverged. Try a smaller --learning-rate.")
        sys.exit(1)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    print(f"Samples: {len(xs)} (train {len(x_train)}, test {len(x_test)})")
    print(
        f"Features: {', '.join(names)} (scaling: {'off' if scaler is None else 'z-score'})"
    )
    print(f"Learning rate: {args.learning_rate}, epochs: {args.epochs}")
    print(f"Epochs run: {model.epochs_run} of {args.epochs}")
    for name, weight in zip(names, model.weights):
        print(f"  weight[{name}] = {weight:.4f}")
    print(f"  bias = {model.bias:.4f}")
    print(
        f"Train MSE: {mean_squared_error(y_train, train_pred):.4f}  "
        f"R^2: {r2_score(y_train, train_pred):.4f}"
    )
    print(
        f"Test  MSE: {mean_squared_error(y_test, test_pred):.4f}  "
        f"R^2: {r2_score(y_test, test_pred):.4f}"
    )

    try:
        exact_weights, exact_bias = fit_normal_equation(x_train, y_train)
        gap = max(
            abs(gd - exact)
            for gd, exact in zip(
                model.weights + [model.bias], exact_weights + [exact_bias]
            )
        )
        print(f"Max |gradient descent - closed form|: {gap:.2e}")
    except ValueError as error:
        print(f"Skipped closed-form check: {error}")

    if args.predict is not None:
        if len(args.predict) != len(names):
            print(f"Error: --predict needs {len(names)} values ({', '.join(names)})")
            sys.exit(1)
        row = args.predict
        if scaler is not None:
            row = scaler.transform([row])[0]
        print(f"Prediction for {args.predict}: {model.predict_one(row):.2f}")

    if args.plot:
        os.makedirs("images", exist_ok=True)
        plot_loss(model.loss_history, "images/loss.png")
        print("Saved chart: images/loss.png")
        if len(names) == 1 and scaler is None:
            plot_fit(xs, ys, model, "images/fit.png")
            print("Saved chart: images/fit.png")
        else:
            print("Skipped fit chart (needs exactly one unscaled feature).")


if __name__ == "__main__":
    main()
