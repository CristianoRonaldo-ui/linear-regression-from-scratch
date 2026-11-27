# Linear Regression from Scratch

A simple linear regression model implemented from scratch in **pure Python** (no NumPy, no scikit-learn), trained with **batch gradient descent** and evaluated with **MSE** and **R²**.

## Features

- `LinearRegression` class with `fit`, `predict`, and a recorded `loss_history`
- Batch gradient descent with configurable `learning_rate` and `epochs`
- Hand-written metrics: mean squared error and R² score
- CSV data loader with clear, line-numbered error messages
- Command-line interface with friendly error handling (non-zero exit codes)
- 5 pytest tests, including a "perfect line" test with a known answer
- `--plot` flag that saves a fitted-line chart and a training-loss chart with Matplotlib

## Project Structure

```
linear-regression-from-scratch/
├── data/
│   └── study_hours.csv        # 20 samples: hours studied -> exam score
├── images/
│   ├── fit.png                # data + learned regression line
│   └── loss.png               # MSE per epoch (log scale)
├── src/
│   ├── data_loader.py         # load_dataset()
│   ├── linear_regression.py   # LinearRegression class
│   ├── metrics.py             # mean_squared_error(), r2_score()
│   ├── plotting.py            # plot_fit(), plot_loss()
│   └── cli.py                 # command-line entry point
├── tests/
│   └── test_linear_regression.py
├── pytest.ini
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt

# Train on the default dataset and predict the score for 6 hours of study
python src/cli.py --predict 6

# Try a different learning rate or number of epochs
python src/cli.py --learning-rate 0.001 --epochs 5000

# Save the fit and loss charts to images/
python src/cli.py --plot

# Run the tests
pytest
```

## Example Output

```
$ python src/cli.py --predict 6
Samples: 20
Learning rate: 0.01, epochs: 5000
Learned line: y = 4.33 * x + 49.04
MSE: 5.99
R^2: 0.9629
Prediction for x = 6.0: 75.00
```

## Visualizations

![Data and fitted regression line](images/fit.png)

![Training loss per epoch](images/loss.png)

The loss drops from 5,310 to 863 after a single epoch and flattens out around epoch 1,000 (MSE 6.05). The remaining 4,000 epochs only improve it to 5.99, which suggests early stopping would save about 80% of the training time.

> The model itself is pure Python. Matplotlib is used only to draw these charts.

The learned values match the closed-form least-squares solution (`w ≈ 4.33`, `b ≈ 49.04`), which confirms that gradient descent converged correctly.

## How It Works

The model fits a straight line `y = w * x + b` by minimizing the mean squared error:

```
MSE = (1/n) * Σ (w * x_i + b - y_i)²
```

Each epoch computes the gradient of the MSE with respect to `w` and `b`, then takes a small step in the opposite direction:

```
dw = (2/n) * Σ error_i * x_i
db = (2/n) * Σ error_i
w  = w - learning_rate * dw
b  = b - learning_rate * db
```

## Learning Rate Experiments

| learning_rate | epochs | Result |
|---|---|---|
| 0.001 | 5000 | Too slow: `w = 5.05`, `b = 44.14` (not converged yet) |
| 0.01  | 1000 | Close but not finished: `w = 4.40`, `b = 48.54` |
| 0.01  | 5000 | Converged: `w = 4.33`, `b = 49.04` |
| 0.05  | 20   | Diverged: MSE grew from 5,310 to over 12,000,000 in 5 epochs |

## Complexity Analysis

| Operation | Time | Space |
|---|---|---|
| `fit` | O(epochs × n) | O(epochs) for `loss_history` |
| `predict` | O(n) | O(n) |
| `mean_squared_error`, `r2_score` | O(n) | O(1) |

## What I Learned

- **Gradient descent is "walking downhill" on the loss surface.** The gradient tells you which direction makes the error bigger, so you step the other way.
- **The learning rate is a trade-off.** Too small and training crawls; too large and every step overshoots the minimum, so the loss explodes instead of shrinking.
- **Defaults matter.** With only 1000 epochs the model was close but not converged, so I raised the default to 5000.
- **Test ML code with data whose answer you already know.** Points on `y = 2x + 1` must produce `w ≈ 2`, `b ≈ 1`.
- **Compare floats with a tolerance** (`pytest.approx`) because gradient descent only gets *close* to the exact answer.
- **R² is easier to interpret than MSE:** an MSE of 5.99 means little on its own, but R² = 0.96 says the model explains about 96% of the variance in exam scores.
- **Python keeps the type you assign:** setting `weight = 2` gives integer predictions, unlike Java where a `double` field turns `2` into `2.0`.

## Future Improvements

- Support multiple features (multivariate linear regression)
- Add feature scaling so larger learning rates stay stable
- Stop early when the loss stops improving
- Plot the loss curve and the fitted line with Matplotlib
