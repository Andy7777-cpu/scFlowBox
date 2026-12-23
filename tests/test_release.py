"""Check metadata, the portable example and the command line entry points."""
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import numpy as np
import pytest
import yaml

import scflowbox
from data.verify_test_data import TEST, verify

ROOT = Path(__file__).resolve().parents[1]


def test_example_and_reference():
    ref = json.loads((ROOT / "results/summary_tables/toy_cpu.json").read_text("utf-8"))
    assert verify() == ref["input_sha256"]
    assert ref["synthetic"] and ref["updates"] == 1 and ref["euler_steps"] == 4
    assert np.isfinite(list(ref["scores"].values())).all()
    rows = list(csv.DictReader((TEST / "toy.csv").read_text("ascii").splitlines()))
    for group in ("control", "target"):
        x = np.array([[float(r[f"x{i}"]) for i in range(8)] for r in rows if r["group"] == group])
        assert x.shape == (16, 8) and np.isfinite(x).all()


def test_versions():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    assert project["version"] == citation["version"] == scflowbox.__version__
    assert project["urls"]["Repository"] == citation["repository-code"]


def test_local_links():
    paths = [ROOT / "README.md", ROOT / "CHANGELOG.md"]
    for part in ("docs", "data", "examples", "environments", "experiments", "results/summary_tables"):
        paths.extend((ROOT / part).rglob("*.md"))
    for doc in paths:
        for target in re.findall(r"\]\(([^)]+)\)", doc.read_text("utf-8")):
            local = target.partition("#")[0]
            if local and "://" not in local:
                assert (doc.parent / local).exists(), (doc, target)


@pytest.mark.parametrize("command", [
    ["examples/run_test_dataset.py"],
    ["experiments/revision/norman.py"],
    ["experiments/revision/summarize_norman.py"],
    ["experiments/revision/train_sciplex3.py"],
    ["experiments/revision/summarize_sciplex3.py"],
    ["-m", "experiments.zebrafish.train"],
    ["-m", "experiments.zebrafish.analyze", "average"],
    ["-m", "experiments.zebrafish.analyze", "evaluate"],
])
def test_entry_point(command):
    subprocess.run([sys.executable, *command, "--help"], cwd=ROOT, check=True, timeout=90)
