# Changelog

## 1.1.0

- Added a small, checksummed synthetic example that runs one optimizer
  update, integrates the velocity and writes predictions and scores.
- Added prepared-input workflows for Norman2019, SciPlex3 and Zebrafish.
  Documented the correspondence between the original configuration names
  and the revised experiments.
- Added per-split summaries, snapshot identity checks, regression tests,
  a Python 3.12 CPU environment and a guide to figure and table coverage.
- Kept the original model, scripts and example early-stopping configuration
  for compatibility. The revised workflows use separate entry points.
