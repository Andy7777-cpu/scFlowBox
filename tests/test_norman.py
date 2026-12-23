"""Small synthetic checks for genetic perturbation grouping and variant names."""
import anndata as ad
import numpy as np
import pytest

from experiments.revision.norman import RECIPES
from experiments.revision.norman_data import read_split, targets


def test_revised_variant_names():
    assert RECIPES["V9"] == "Pot_woGateReg"
    assert "V7" not in RECIPES and "V8" not in RECIPES
    assert targets("A+B") == targets("B+A")
    assert targets("A+ctrl") == targets("ctrl+A")


def make_split(path, test_labels):
    for subset, labels in [("train", ["ctrl", "A+ctrl", "B+ctrl", "C+D"]), ("test", test_labels)]:
        x = ad.AnnData(X=np.zeros((len(labels), 5), dtype=np.float32))
        x.obs_names = [f"{subset}_{i}" for i in range(len(labels))]
        x.obs["condition"] = labels
        x.var["gene_name"] = list("ABCDE")
        x.obsm["X_pca"] = np.zeros((len(labels), 2))
        x.varm["PCs"] = np.eye(5, 2)
        x.varm["X_mean"] = np.zeros((5, 1))
        x.write_h5ad(path / f"adata_{subset}_pca_50_split_0.h5ad")


@pytest.mark.parametrize("duplicate", ["ctrl+A", "D+C"])
def test_reject_training_conditions_in_other_order(tmp_path, duplicate):
    make_split(tmp_path, ["ctrl", duplicate])
    with pytest.raises(ValueError, match="training perturbation"):
        read_split(tmp_path, 0)


def test_only_individually_perturbed_targets_count_as_seen(tmp_path):
    make_split(tmp_path, ["ctrl", "C+ctrl", "C+E", "B+D", "A+B"])
    with pytest.warns(UserWarning, match="Nonstandard split"):
        _, _, tasks = read_split(tmp_path, 0)
    assert tasks == {"unseensingle": ["C+ctrl"], "comboseen0": ["C+E"],
                     "comboseen1": ["B+D"], "comboseen2": ["A+B"]}
