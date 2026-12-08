# Linear Regression From Scratch

Multiple linear regression in pure Python (no NumPy, no scikit-learn), trained with batch gradient descent and **verified against the exact closed-form solution**, which I solve myself with Gaussian elimination.

On the [Advertising dataset](https://www.statlearning.com/) (200 markets; TV, radio and newspaper budgets → sales), the model reaches **R² = 0.851 on a held-out test set**, and gradient descent matches the closed-form optimum to within **4.3 × 10⁻¹⁴**.

## Features

- **Multiple features**: `y = w₁x₁ + … + w_dx_d + b`, trained with batch gradient descent
- **Seeded train/test split**, so the reported metrics come from data the model never saw during training
- **Z-score feature scaling** (`StandardScaler` with `fit`/`transform`), fitted on the training set only to avoid data leakage
- **Closed-form check**: solves the normal equation `(XᵀX)w = Xᵀy` with Gaussian elimination and partial pivoting, then reports the gap to gradient descent
- **Early stopping**: stops when the loss improves by less than `--tol`
- CSV loader that handles any number of columns, skips unnamed index columns and reports bad rows by line number
- Hand-written MSE and R²; loss and fit charts with Matplotlib
- **23 pytest tests**

## How to run

```bash
pip install -r requirements.txt

# Advertising data, z-score scaling, default settings
python src/cli.py

# Early stopping: allow up to 100,000 epochs, stop once the loss stops improving
python src/cli.py --epochs 100000 --tol 1e-12 --learning-rate 0.1

# Predict sales for TV=150, radio=25, newspaper=30
python src/cli.py --predict 150 25 30

# Original one-feature dataset, without scaling, with charts
python src/cli.py --data data/study_hours.csv --no-scale --plot

# Run the tests
pytest
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data/advertising.csv` | CSV file with a header row |
| `--target` | last column | Column to predict |
| `--learning-rate` | `0.01` | Gradient descent step size |
| `--epochs` | `5000` | Maximum number of training passes |
| `--tol` | off | Early stopping tolerance |
| `--test-ratio` | `0.2` | Fraction of samples held out for testing |
| `--seed` | `42` | Seed for the train/test split |
| `--no-scale` | off | Train on raw features |
| `--predict` | none | Feature values to predict, in column order |
| `--plot` | off | Save charts to `images/` |

## Results (Advertising, 160 train / 40 test)

```
weight[TV]        = 3.4728
weight[radio]     = 2.8047
weight[newspaper] = 0.0998
bias              = 13.9656
Train MSE: 2.1330  R^2: 0.9097
Test  MSE: 6.0719  R^2: 0.8513
Max |gradient descent - closed form|: 4.26e-14
```

Because the features are standardized, each weight means "change in sales for a one-standard-deviation increase in that budget", so the weights can be compared directly. **Newspaper's weight is about 30× smaller than TV's**. This matches the conclusion in *An Introduction to Statistical Learning* that newspaper advertising adds almost nothing once TV and radio are known.

### Gradient descent vs. the exact solution

| Epochs | Max gap to closed-form solution |
|---|---|
| 200 | 2.46 × 10⁻¹ |
| 5,000 | **4.26 × 10⁻¹⁴** |

### Why feature scaling matters

| Setup | Epochs run | Gap to exact solution | Train MSE |
|---|---|---|---|
| Scaled, lr = 0.01, early stopping | 1,011 | 5.7 × 10⁻⁶ | 2.13 |
| Scaled, lr = 0.1, early stopping | **106** | 1.6 × 10⁻⁶ | 2.13 |
| Unscaled, lr = 0.01 | diverged | — | — |
| Unscaled, lr = 0.00001 | 20,000 (cap), not converged | 3.02 | 3.46 |

Without scaling, TV budgets (up to ~300) force a tiny learning rate to avoid divergence, and that tiny rate leaves the other parameters barely moving. After 20,000 epochs the bias had only reached 0.18. With scaling, the same model converges in **106 epochs, more than 188× fewer**. Interestingly, the unscaled model's test R² (0.851) looks almost as good. Only the comparison with the closed-form solution reveals that it has not reached the optimum.

### Single-feature baseline (`study_hours.csv`, 16 train / 4 test)

`y = 4.19x + 49.83`, Train R² 0.9565, Test R² 0.9749. With only 4 test points, the test score happens to be higher than the training score. This is a reminder that metrics on tiny test sets are noisy, and a reason this project moved to a larger dataset.

## How it works

**Gradient descent.** Each epoch computes the prediction error for every sample, then moves each weight against its gradient `(2/n) · Σ errorᵢ · xᵢⱼ`. All gradients are computed before any weight is updated.

**Normal equation.** Adding a column of 1s to X folds the bias into the weights. The program builds `XᵀX` and `Xᵀy`, then solves the system by Gaussian elimination: partial pivoting (swap the largest value into the pivot position for numerical stability), forward elimination, and back substitution. It raises a clear error if features are linearly dependent (singular matrix).

**Early stopping.** Training stops when one epoch improves the loss by less than `tol`. This trades a tiny amount of precision (about 10⁻⁶ here) for far fewer epochs.

## Complexity

Here n = samples, d = features, E = epochs.

| Operation | Time |
|---|---|
| Gradient descent `fit` | O(E · n · d) |
| Normal equation | O(n · d² + d³) |
| `StandardScaler.fit` / `transform` | O(n · d) |
| `predict_one` | O(d) |

The normal equation is exact and fast for small d, but the O(d³) solve becomes expensive with thousands of features. In that setting, gradient descent's O(n · d) cost per epoch is the better trade-off.

## Project structure

```
linear-regression-from-scratch/
├── data/
│   ├── advertising.csv      # ISLR Advertising data (200 rows)
│   └── study_hours.csv      # original one-feature dataset
├── images/                  # charts saved with --plot
├── src/
│   ├── cli.py               # argparse command-line interface
│   ├── data_loader.py       # CSV loading + seeded train/test split
│   ├── linear_regression.py # gradient descent model with early stopping
│   ├── metrics.py           # MSE and R²
│   ├── normal_equation.py   # Gaussian elimination + closed-form fit
│   ├── plotting.py          # Matplotlib charts
│   └── scaling.py           # z-score StandardScaler
└── tests/                   # 23 pytest tests
```

## What I learned

- **Evaluate on held-out data.** Metrics on the training set only show how well the model memorized it.
- **Fit preprocessing on the training set only.** The scaler learns its mean and standard deviation from `x_train` and reuses them for the test set and for new predictions. Otherwise test information leaks into training.
- **Feature scaling is a requirement, not decoration.** It decided whether gradient descent converged in 106 epochs, crawled for 20,000, or diverged.
- **Verify against a known answer.** Comparing against the closed-form solution proved the implementation correct to 10⁻¹⁴, and caught an unconverged model that a single R² score made look fine.
- **Numerical care matters.** Partial pivoting avoids dividing by tiny numbers, and floats need tolerance-based comparisons such as `pytest.approx`.
- **Keep old code working.** The multi-feature model still accepts plain numbers, so the original tests and the one-feature workflow kept passing unchanged.
- **Test both branches of an `if`.** A mis-indented line worked with scaling on but crashed with `--no-scale`. Running both paths caught it.

## Data

Advertising data from *An Introduction to Statistical Learning* (James, Witten, Hastie & Tibshirani), [statlearning.com](https://www.statlearning.com/).
