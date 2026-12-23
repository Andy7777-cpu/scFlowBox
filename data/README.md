# Data and split preparation

## Included study data

The [H5AD data guide](study/README.md) links observed cells, model predictions,
velocity corrections and a public SciPlex3 count subset. Use the
[verification script](../examples/verify_study_data.py) to check the files
and recalculate the Figure 2 errors.

The [toy CSV](test/toy.csv) contains only synthetic numbers. It is the only
dataset needed for the synthetic quick start. Run `python data/verify_test_data.py`
to check its SHA-256 digest after normalizing line endings.

## Full benchmark inputs

The links below identify the public source studies or processed-data provider.
A raw download still requires the filtering, annotations and split preparation
described in Supplementary Section S2. Keep the original files, ordered cell
and feature identifiers and a digest of each input with your experiment.

| Study | Source | Expected local input |
| --- | --- | --- |
| Norman2019 | [GEARS processed Norman data](https://github.com/snap-stanford/GEARS) | [Paired training and test AnnData files](../experiments/revision/README_norman.md#required-inputs) in `data/norman2019/` |
| SciPlex3 | [Srivatsan et al., GEO GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944) | [Expression, fingerprints and split metadata](../experiments/revision/README_sciplex3.md#inputs) in `data/sciplex3/` |
| Zebrafish | [Saunders et al., GEO GSE202639](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE202639) | [Aligned AnnData](../experiments/zebrafish/README.md#inputs) at `data/zebrafish_processed.h5ad` |

## Preparation checks

- **Norman2019.** Use the 5,045 genes retained in the processed data.
  After excluding perturbations missing from the GEARS graph, the study
  had 89,357 cells. Generate simulation splits with seeds 1–5. Reserve
  500 controls with seed 2024, using the same reserved pool in each split.
  Exclude these cells from training. Fit the 50-component PCA independently
  on each training split. Use its means and loadings to project test cells.
  Keep the gene identifiers needed to interpret the differential expression
  rankings. The 561 test records across splits include 185 single-gene
  perturbations and 376 gene pairs.
- **SciPlex3.** Use the same 500 log-transformed genes across splits. The
  selection population for those genes is unknown. The study shuffled 188
  drugs with seed 0 and held out groups of 47 drugs for splits 6–9. Preserve
  the original ordered drug list and split manifest. Split 10 retests nine
  drugs (Hesperadin, TAK-901, Dacinostat, Givinostat, Belinostat, Quisinostat,
  Alvespimycin, Tanespimycin and Flavopiridol). Each split holds out all doses
  and cell lines for the selected drugs. The training script reserves
  control cells and fits the two PCA transforms within the split.
- **Zebrafish.** Keep the same ordered 100-dimensional alignment in every
  split. Each run excludes a perturbation at one developmental stage. The
  alignment reference population is unknown. Keep source cell IDs to check
  that all checkpoint predictions refer to the same ordered controls.

The repository does not include the full processed datasets, split manifests
or a complete raw-to-processed pipeline. Independently prepared inputs can
yield different results even when the dimensions and sample counts match.
