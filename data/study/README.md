# H5AD data for analysis and figure checks

From a clone of scFlowBox, install the [software](../../README.md#install-and-run)
and run the following command from the repository root. This reads all four
H5AD files, verifies the [checksums](SHA256SUMS), recomputes the 15 comparisons
in Figure 2 and checks the Figure 3 velocity decompositions and SciPlex3 groups.
It runs on CPU without training or downloading additional data.

```bash
python examples/verify_study_data.py
```

| File | Shape | Meaning of a row |
| --- | ---: | --- |
| [Norman2019 observed](norman2019_observed.h5ad) | 1,244 × 50 | One measured cell, represented by 50 principal components |
| [Norman2019 predictions](norman2019_predictions.h5ad) | 7,500 × 50 | One model-generated cell state, grouped by method and condition |
| [Norman2019 guidance](norman2019_guidance.h5ad) | 2,000 × 50 | One of 500 control states evaluated under one of four conditions |
| [SciPlex3 counts](sciplex3_24h.h5ad) | 2,104 × 27,303 | One measured cell at 24 hours, with sparse integer counts |

Read the included files with AnnData.

```python
from pathlib import Path
import anndata as ad

folder = Path("data/study")
observed = ad.read_h5ad(folder / "norman2019_observed.h5ad")
predicted = ad.read_h5ad(folder / "norman2019_predictions.h5ad")
jun = observed[observed.obs["condition"] == "JUN+ctrl"]
mask = (predicted.obs["condition"] == "JUN+ctrl") & (predicted.obs["method"] == "scFlowBox")
print(jun.shape, predicted[mask].shape)  # (235, 50) (500, 50)
counts = ad.read_h5ad(folder / "sciplex3_24h.h5ad")
print(counts.obs.groupby(["cell_line", "control"], observed=True).size())
```

## Norman2019

Source data come from [Norman et al.](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344)
via the [GEARS](https://github.com/snap-stanford/GEARS) processed dataset.
These files contain the scFlowBox study's split 0 figure exports. `X` stores
PCA coordinates in PC1–PC50 order. Row identifiers are local to these exports.
The source expression matrix and training PCA loadings are separate inputs.

### Figure 2

The [observations](norman2019_observed.h5ad) include 500 reserved controls
and 241 FOXL2, 235 JUN and 268 CDKN1B cells. Each of five methods contributes
500 predictions per condition. There are no observed cell-to-cell matches.
Compare populations by condition. For the [error table](norman2019_errors.csv),
shift is the Euclidean distance between population means. Shape is the empirical
energy distance after centering each group independently, including self-pairs.

These are selected examples. They cannot establish aggregate performance.
The CellFlow run for this figure used PCA-derived condition features and
50,000 updates. The ESM-2 comparison in the benchmark tables used a separate
run. The STATE run here used 8,000 updates.

### Figure 3

The four targets are ARID1A, DUSP9, PRDM1 and SPI1. The V9 outputs use seed 1,
EMA weights after 4,000 updates and flow time 0.5. Join `obs["control_id"]`
to the observed file's row names. A control appears once per target, so the
2,000 records refer to 500 distinct controls. The three velocity arrays are
in `layers["velocity_base"]`, `layers["velocity_correction"]` and
`layers["velocity_guided"]`. The correction is the decoded velocity difference
at its original magnitude. `obs["displayed"]` identifies the eight arrows per
panel used in Figure 3A. The [potential scores](norman2019_potentials.csv)
include projected coordinates and scores for controls and observed perturbed
cells under each target, including the observations in Figure 3B.

## SciPlex3

The [source study](https://doi.org/10.1126/science.aax6234) is by Srivatsan
et al. This count subset is adapted from **Peidli et al., scPerturb v1.4**,
[Zenodo record 13350497](https://doi.org/10.5281/zenodo.13350497), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please retain
the attribution and indicate changes when redistributing this subset.
The repository's software license applies to code.

We selected 24-hour observations in A549, K562 and MCF7 for the nine drugs
named in the study's split 10 and included vehicle controls. Drug names
follow the public source file. The subset includes four doses (10, 100,
1,000 and 10,000 nM) and two replicates. Sampling used seed 42 and took up
to eight cells per cell line, drug, dose and replicate and 64 controls per
cell line and replicate. The [group counts](sciplex3_groups.csv) cover 222
groups with 1,720 treated cells and 384 controls.

We retained the original counts and removed features that were zero across
the entire subset. `obs["source_row"]` and `var["source_column"]` use zero-based
positions in the original H5AD. This illustrative subset is independent of
the study's log-transformed 500-gene input. It cannot recreate the benchmark
split or be passed directly to the full training workflow.

To rebuild the count subset, download the [full public H5AD](https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1)
and use the [extraction script](build_sciplex3_subset.py). The script checks
the source SHA-256 digest before reading the data.

```bash
python data/study/build_sciplex3_subset.py SrivatsanTrapnell2020_sciplex3.h5ad outputs/sciplex3_24h.h5ad
```

For the complete study input specifications, see [data preparation](../README.md).
