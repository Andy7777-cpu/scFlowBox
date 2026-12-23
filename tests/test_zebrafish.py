import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.zebrafish.analyze import (
    CONDITIONS, STEPS, average, centroid_accuracy, checked, evaluate, score, write_average,
)
from experiments.zebrafish.train import prepare


class ZebrafishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = np.array(["source1", "source2"])
        self.axes = np.array([f"f{i}" for i in range(100)])

    def snapshot(self, c, step, value, **changes):
        sub = self.root / c
        sub.mkdir(exist_ok=True)
        kwargs = dict(X_aligned=np.full((2, 100), value), source_cell_id=self.ids,
                      aligned_features=self.axes, condition=c, iteration=step, train_seed=42)
        kwargs.update(changes)
        np.savez(sub / f"iter{step:06d}.npz", **kwargs)

    def test_eight_conditions(self):
        self.assertEqual(STEPS, tuple(range(1500, 5101, 300)))
        (self.root / "truth").mkdir()
        for i, c in enumerate(CONDITIONS):
            for step in STEPS:
                self.snapshot(c, step, step + i)
            write_average(self.root, self.root / "avg", c, 42)
            np.savez(self.root / "truth" / f"{c}.npz", X_aligned=np.full((2, 100), 3300+i),
                     aligned_features=self.axes, condition=c, cell_id=["a","b"], source_cell_id=self.ids)
        rows = evaluate(self.root / "avg", self.root / "truth", 42, 0)
        self.assertEqual(len(rows), 9)
        self.assertEqual(rows[-1]["CA"], 1.0)
        self.assertEqual(rows[-1]["aligned_rmse"], 0.0)

    def test_reject_misaligned_exports(self):
        c = CONDITIONS[0]
        self.snapshot(c, STEPS[0], 1)
        with self.assertRaises(FileNotFoundError):
            average(self.root, c, 42)
        for change in ({"iteration": 1500}, {"train_seed": 2}, {"condition": CONDITIONS[1]},
                       {"aligned_features": self.axes[::-1]}, {"source_cell_id": self.ids[::-1]},
                       {"source_cell_id": ["a", "a"]}):
            self.snapshot(c, STEPS[1], 1, **change)
            with self.assertRaises(ValueError):
                average(self.root, c, 42)
        with self.assertRaises(ValueError):
            checked(np.full((2, 100), np.nan), self.ids, self.axes)

    def test_distances_and_strict_ties(self):
        x = np.array([[0.], [2.]])
        y = x + 1
        self.assertEqual(score(x, y), dict(E_sq=2, E_l2=1, endpoint_l2=1, aligned_rmse=1))
        self.assertEqual(centroid_accuracy(x, np.ones_like(x)), 0)

    def test_holdout_exclusion(self):
        c = "noto_control_18"
        labels = np.array([c, "control_control_18", "control_control_24", "mafba_control_18"])
        x = np.arange(4).reshape(-1, 1)
        source, target, sample, _, pert, _ = prepare(
            x, labels, np.array([False, True, True, False]), c, 42, 123)
        self.assertEqual((source.tolist(), target.tolist(), pert.tolist()), ([1], [0], [3]))
        ctrl, group, codes = sample(8)
        self.assertTrue((ctrl == 1).all() and (group == 3).all())
        self.assertEqual(codes.shape, (8, 16))

    def test_export_contract(self):
        """Exercise the command with mock predictions, without loading JAX or study data."""
        from unittest.mock import patch
        from experiments.zebrafish import train

        class FakeTrainer:
            _dynamic_guidance_ratio_cap = 0.2

            def __init__(self):
                self.history = {"loss_total": []}

            def train(self, ctrl, pert, codes, *, num_iterations, save_dir, **kwargs):
                np.testing.assert_array_equal(pert[:, 0], [3.0])
                self.history["loss_total"].extend([0.0] * num_iterations)
                Path(save_dir).mkdir()
                (Path(save_dir) / "last_model.pkl").touch()

            def predict(self, x, cond, n_steps):
                self.last_steps = n_steps
                return x + len(self.history["loss_total"])

        trainer = FakeTrainer()
        c = "noto_control_18"
        x = np.repeat(np.arange(4.)[:, None], 100, axis=1)
        data = (x, np.array(["a", "b", "c", "d"]), self.axes,
                np.array([c, "control_control_18", "control_control_24", "mafba_control_18"]),
                np.array([False, True, True, False]))
        args = ["train", "--data", "input.h5ad", "--condition", c, "--output",
                str(self.root), "--source-seed", "123"]
        with patch.object(train, "read_data", return_value=data), \
                patch.object(train, "make_trainer", return_value=trainer), patch("sys.argv", args):
            train.main()
        self.assertEqual(trainer.last_steps, 100)
        self.assertEqual(len(trainer.history["loss_total"]), 5100)
        mean, ids, features = average(self.root / "snapshots", c, 42)
        np.testing.assert_array_equal(ids, ["b"])
        np.testing.assert_array_equal(features, self.axes)
        np.testing.assert_array_equal(mean, np.full((1, 100), 3301))
        with np.load(self.root / "truth" / f"{c}.npz", allow_pickle=False) as truth:
            np.testing.assert_array_equal(truth["cell_id"], ["a"])
            np.testing.assert_array_equal(truth["source_cell_id"], ids)
