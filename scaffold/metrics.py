"""Error measures shared by the models and the evaluator."""

import numpy as np


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Return R2, RMSE, MAE and the median error in percent."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    spread = np.sum((actual - actual.mean()) ** 2)
    return {
        "n": len(actual),
        "r2": (
            float(1 - np.sum(error**2) / spread)
            if spread > 0
            else float("nan")
        ),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "median_error_pct": float(np.median(np.abs(error) / actual) * 100),
    }


def log_rmse(actual, predicted) -> float:
    """Log10 error, which treats soft and stiff materials equally."""
    ratio = np.log10(np.asarray(predicted, float) / np.asarray(actual, float))
    return float(np.sqrt(np.mean(ratio**2)))
