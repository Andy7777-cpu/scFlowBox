#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import subprocess
import sys
import pandas as pd

REPO = Path(os.environ.get("CELLFLOW_REPO_ROOT", ".")).resolve()

EVALUATOR = REPO / "docs/cellflow_extensions/evaluate_zebrafish_final_predictions.py"

DATA_PATH = Path(os.environ.get("ZEBRAFISH_EVAL_DATA_PATH", "data/zebrafish_flowbox_eval_Xaligned100_final8.h5ad"))

CELLFLOW_ROOT = REPO / "outputs_final_multiheldout_cellflow2000_10000/cellflow_final8"

# 使用已经生成的 noto ensemble。这个目录下应有：
# cdx4_cdx1a_36/flowbox_best_pred_cdx4_cdx1a_36.h5ad
# ...
# noto_control_18/flowbox_best_pred_noto_control_18.h5ad
SCFLOWBOX_ROOT = REPO / "outputs_final_multiheldout_ensemble_noto_10000/scflowbox"

OUT_DIR = REPO / "final_zebrafish_results/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "zebrafish_final_10000_cellflow2000_vs_scflowbox_noto_ensemble.csv"
OUT_TEX = OUT_DIR / "zebrafish_final_10000_cellflow2000_vs_scflowbox_noto_ensemble.tex"

cmd = [
    sys.executable,
    str(EVALUATOR),
    "--data_path", str(DATA_PATH),
    "--cellflow_root", str(CELLFLOW_ROOT),
    "--scflowbox_roots", str(SCFLOWBOX_ROOT),
    "--out_csv", str(OUT_CSV),
    "--out_tex", str(OUT_TEX),
]

print("[RUN]", " ".join(cmd))
subprocess.run(cmd, check=True)

df = pd.read_csv(OUT_CSV)

# 同步保存一个简短别名，方便论文引用
ALIAS_CSV = OUT_DIR / "zebrafish_final_10000_cellflow_vs_scflowbox.csv"
ALIAS_TEX = OUT_DIR / "zebrafish_final_10000_cellflow_vs_scflowbox.tex"
df.to_csv(ALIAS_CSV, index=False)
df.to_latex(ALIAS_TEX, index=False, escape=True)

print("\n[DONE] Final CSV:", OUT_CSV)
print("[DONE] Alias CSV:", ALIAS_CSV)
print("[DONE] Final TEX:", OUT_TEX)
print("[DONE] Alias TEX:", ALIAS_TEX)

print("\nFinal comparison:")
print(df[[
    "condition",
    "CellFlow_pred_cells",
    "scFlowBox_pred_cells",
    "CellFlow_E_distance",
    "scFlowBox_E_distance",
    "Delta_E_scFlowBox_minus_CellFlow",
    "Relative_change",
    "Winner",
    "CellFlow_RMSE_mean",
    "scFlowBox_RMSE_mean",
    "CellFlow_fraction_overlap",
    "scFlowBox_fraction_overlap",
]].to_string(index=False))

print("\nWin count:")
print(df["Winner"].value_counts())

print("\nMean E-distance:")
print(df[["CellFlow_E_distance", "scFlowBox_E_distance"]].mean())

print("\nMean RMSE:")
print(df[["CellFlow_RMSE_mean", "scFlowBox_RMSE_mean"]].mean())

print("\nMean fraction overlap:")
print(df[["CellFlow_fraction_overlap", "scFlowBox_fraction_overlap"]].mean())
