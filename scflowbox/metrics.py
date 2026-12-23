"""Population metrics for small arrays. Rows are cells, columns are features."""
import numpy as np
from scipy.spatial.distance import cdist


def _pair(observed, predicted):
    x, y = (np.asarray(a, dtype=np.float64) for a in (observed, predicted))
    if x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or x.shape[1] != y.shape[1]:
        raise ValueError("Expected nonempty cell matrices with matching feature counts")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("All entries must be finite")
    return x, y


def population_scores(observed, predicted):
    """Evaluate scores with self-pairs and no square root on energy distance.

    This full-matrix implementation requires quadratic memory. Use prepared
    subsamples for large data and retain their identifiers.
    """
    x, y = _pair(observed, predicted)
    diff = x.mean(axis=0) - y.mean(axis=0)
    z = np.vstack((x, y))
    d2 = cdist(z, z, metric="sqeuclidean")
    positive = d2[d2 > 0]
    bandwidth = float(np.median(positive)) if positive.size else 1.0
    n = len(x)

    def contrast(a):
        return float(a[:n, :n].mean() + a[n:, n:].mean() - 2 * a[:n, n:].mean())

    return {
        "e_sq": float(2 * diff @ diff),
        "energy_l2": -contrast(np.sqrt(d2)),
        "mmd_squared": contrast(np.exp(-d2 / (2 * bandwidth + 1e-8))),
        "rmse_mean": float(np.sqrt(np.mean(diff**2))),
    }


def centroid_accuracy(observed, predicted):
    """Score matched condition centroids in the same order. Ties get zero."""
    x, y = _pair(observed, predicted)
    if x.shape != y.shape or len(x) < 2:
        raise ValueError("Provide the same two or more conditions in the same order")
    d = cdist(y, x)
    return float(np.sum(d > np.diag(d)[:, None]) / (len(x) * (len(x) - 1)))
