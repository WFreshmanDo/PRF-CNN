"""Recompute the test and calibration RMSEs from archived predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
ALPHAS = np.logspace(-4, 4, 17)
METHODS = {
    "Raw": [],
    "Pred": ["prediction_log10_k"],
    "PredW": ["prediction_log10_k", "w50_um"],
    "PredPhi": ["prediction_log10_k", "phi_total"],
    "PredPhiW": ["prediction_log10_k", "phi_total", "w50_um"],
    "PhiW": ["phi_total", "w50_um"],
}


def fit(features, target, folds):
    """Select ridge strength by five-fold validation and refit on all labels."""
    def ridge_path(x, y):
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale <= 1e-12] = 1.0
        z = (x - center) / scale
        gram = z.T @ z / len(y)
        rhs = z.T @ (y - y.mean()) / len(y)
        values, vectors = np.linalg.eigh(gram)
        coef = vectors @ ((vectors.T @ rhs)[:, None] / (values[:, None] + ALPHAS))
        coef /= scale[:, None]
        return coef, y.mean() - center @ coef

    errors = []
    for fold in range(5):
        valid = folds == fold
        coef, intercept = ridge_path(features[~valid], target[~valid])
        residual = features[valid] @ coef + intercept - target[valid, None]
        errors.append(np.mean(residual ** 2, axis=0))
    scores = np.mean(errors, axis=0)
    # Resolve ties in favor of stronger regularization.
    best = np.flatnonzero(np.isclose(scores, scores.min(), rtol=1e-12, atol=1e-14))[-1]
    coef, intercept = ridge_path(features, target)
    return coef[:, best], intercept[best]


def evaluate():
    synthetic = pd.read_csv(DATA / "synthetic_test.csv")
    rock = pd.read_csv(DATA / "rock.csv")
    y = rock.reference_log10_k.to_numpy()
    weights = rock.source_weight.to_numpy()
    raw = rock.prediction_log10_k.to_numpy()
    error = synthetic.prediction_log10_k - synthetic.reference_log10_k
    print(f"Synthetic test RMSE: {np.sqrt(np.mean(error ** 2)):.6f} dex")
    print(f"Rock zero-shot RMSE: {np.sqrt(np.average((raw-y)**2, weights=weights)):.6f} dex")
    with np.load(DATA / "splits.npz", allow_pickle=False) as splits:
        train = splits["calibration_indices"]
        test = splits["holdout_mask"]
        folds = splits["inner_fold"]
    print("Mean held-out RMSE over 100 splits (dex)")
    for method, columns in METHODS.items():
        features = rock[columns].to_numpy()
        scores = []
        for selected, held, fold in zip(train, test, folds, strict=True):
            if columns:
                coef, intercept = fit(features[selected], y[selected], fold)
                prediction = features[held] @ coef + intercept
            else:
                prediction = raw[held]
            mse = np.average((prediction - y[held]) ** 2, weights=weights[held])
            scores.append(np.sqrt(mse))
        print(f"{method:10s} {np.mean(scores):.6f}")


if __name__ == "__main__":
    evaluate()
