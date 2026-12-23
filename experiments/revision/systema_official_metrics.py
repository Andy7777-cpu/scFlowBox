"""scFlowBox implementation of the Systema metrics (Supplementary Section S4).

Metric definitions follow https://github.com/mlbio-epfl/systema. This module
implements the equations locally and does not require the Systema package.
"""
import numpy as np
from scipy.stats import pearsonr


def get_topk_de_gene_ids(ctrl, post, k=20):
    """Indices of the largest absolute changes relative to training controls."""
    scores = np.abs(np.asarray(post) - np.asarray(ctrl))
    return np.argsort(scores)[-k:]


def _correlation(x, y):
    if min(x.size, y.size) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(pearsonr(x, y)[0])


def condition_metrics(X_true, X_pred, control_mean, pert_mean, top20_de_idxs):
    """Compare two gene-level centroids using both training references."""
    observed, predicted, ctrl, pert = (
        np.asarray(x, dtype=np.float64) for x in (X_true, X_pred, control_mean, pert_mean)
    )
    top = np.asarray(top20_de_idxs, dtype=int)
    if top.size == 0:
        raise ValueError("The selected feature set is empty.")
    result = {}
    for suffix, reference in (("", ctrl), ("_allpert", pert)):
        obs_shift = observed - reference
        pred_shift = predicted - reference
        result["corr_all" + suffix] = _correlation(obs_shift, pred_shift)
        result["corr_20de" + suffix] = _correlation(obs_shift[top], pred_shift[top])

    squared_error = np.square((predicted - ctrl) - (observed - ctrl))
    for group, errors in (("all", squared_error), ("20de", squared_error[top])):
        result["mse_" + group] = float(errors.mean())
        result["rmse_" + group] = float(np.sqrt(errors.mean()))

    predicted_top = get_topk_de_gene_ids(ctrl, predicted)
    result["jaccard"] = np.intersect1d(top, predicted_top).size / np.union1d(top, predicted_top).size
    return result


def centroid_accuracy(pred_mu, true_mu, conds):
    """Pairwise wins per centroid and overall. Equal distances are not wins."""
    keys = list(conds)
    if len(keys) < 2:
        raise ValueError("Centroid accuracy needs at least two conditions.")
    truth = np.asarray([true_mu[c] for c in keys], dtype=np.float64)
    scores = {}
    # Keep only one row of pairwise distances in memory.
    for i, name in enumerate(keys):
        distances = np.linalg.norm(truth - np.asarray(pred_mu[name], dtype=np.float64), axis=1)
        scores[name] = np.count_nonzero(distances > distances[i]) / (len(keys) - 1)
    return float(np.mean(list(scores.values()))), scores
