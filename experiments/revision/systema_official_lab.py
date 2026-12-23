"""Build evaluation rows for the Norman2019 and SciPlex3 protocols."""
from collections.abc import Mapping

import numpy as np

from systema_official_metrics import condition_metrics, get_topk_de_gene_ids


def rows_from_profiles(dataset, k, cell_line, method, conds, pred_x, true_x,
                       ctrl_mean, pert_mean, deg20, extra=None):
    """Use cell-line-specific references when the condition maps to a cell line."""
    rows = []
    for c in conds:
        if isinstance(cell_line, Mapping):
            line = cell_line[c]
            ctrl, reference = ctrl_mean[line], pert_mean[line]
        else:
            line, ctrl, reference = cell_line, ctrl_mean, pert_mean
        row = dict(dataset=dataset, split=k, method=method, condition=c, cell_line=line)
        if dataset == "Norman2019":
            row["n_genes"] = 1 if "ctrl" in c.split("+") else 2
        row.update({key: values[c] for key, values in (extra or {}).items()})
        row.update(condition_metrics(true_x[c], pred_x[c], ctrl, reference, deg20[c]))
        rows.append(row)
    return rows


def norman_deg20(ad_te, conds, ctrl_mu_x, true_x):
    """Use all 20 annotated genes when present, otherwise rank by absolute change."""
    annotations = ad_te.uns.get("top_non_dropout_de_20", {})
    names = ad_te.var_names.astype(str)
    lookup = {}
    if "condition_name" in ad_te.obs:
        lookup = ad_te.obs.groupby("condition", observed=True)["condition_name"].first().to_dict()
    indices, rules = {}, {}
    for c in conds:
        genes = annotations.get(str(lookup.get(c, c)), [])
        idx = np.flatnonzero(np.isin(names, np.asarray(genes).astype(str).ravel()))
        if len(idx) == 20:
            rules[c] = "top_non_dropout_de_20"
        else:
            idx = get_topk_de_gene_ids(ctrl_mu_x, true_x[c], k=20)
            rules[c] = "|post-ctrl| top-20"
        indices[c] = idx
    return indices, rules
