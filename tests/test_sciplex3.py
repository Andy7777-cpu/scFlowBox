"""Exercise paired-seed aggregation with tiny synthetic CSVs, without JAX."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.revision import summarize_sciplex3 as summary


class SciPlex3SummaryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def write_run(self, split, seed):
        # Split 10 retests a condition from split 6, with a different score.
        ids = ["shared", "b"] if split == 6 else ["shared" if split == 10 else str(split)]
        score = (0.6 if split == 10 else 0.0) + 0.2 * (seed - 1)
        for name, columns in summary.COLUMNS.items():
            keys = (dict(cell_line=["A549", "K562", "MCF7"], task="ALL")
                    if name == "ca" else dict(condition=ids))
            frame = pd.DataFrame(dict(split=split, seed=seed, **keys, **dict.fromkeys(columns, score)))
            frame.to_csv(self.folder / f"{name}_s{seed}_sched4000_split{split}_step4000.csv", index=False)

    @patch.object(summary, "COUNTS", {6: 2, 7: 1, 8: 1, 9: 1, 10: 1})
    def test_profile_and_centroid_weighting(self):
        for split in range(6, 11):
            for seed in (1, 2):
                self.write_run(split, seed)
        result = summary.summarize(self.folder).set_index("splits")
        self.assertEqual(result.n_records.to_dict(), {"6-9": 5, "10": 1, "6-10": 6})
        self.assertAlmostEqual(result.loc["6-9", "rmse_all"], 0.1)
        self.assertAlmostEqual(result.loc["10", "rmse_all"], 0.7)
        # Pool six condition records for profile metrics and five splits for CA.
        self.assertAlmostEqual(result.loc["6-10", "encoded_e_dist_l2"], (5 * 0.1 + 0.7) / 6)
        self.assertAlmostEqual(result.loc["6-10", "rmse_all"], (5 * 0.1 + 0.7) / 6)
        self.assertAlmostEqual(result.loc["6-10", "ca_gene"], (4 * 0.1 + 0.7) / 5)

    @patch.object(summary, "COUNTS", {6: 2})
    def test_missing_second_seed_is_an_error(self):
        self.write_run(6, 1)
        with self.assertRaisesRegex(FileNotFoundError, "conv_s2_sched4000_split6"):
            summary.summarize(self.folder)
