import json
from pathlib import Path
import tempfile
import unittest

from src.nested_folds import (
    checkpoint_dir,
    mask_jobs,
    segmentation_split,
    validate_checkpoint,
)


class NestedFoldsTest(unittest.TestCase):
    def setUp(self):
        self.folds = {f"case-{fold}-{i}": fold for fold in range(3) for i in range(12)}

    def test_downstream_mask_models_exclude_the_entire_outer_test_fold(self):
        for outer in range(3):
            with self.subTest(outer=outer):
                jobs = dict(mask_jobs(self.folds, outer))
                self.assertEqual(set(jobs), {0, 1, 2})
                for target, excluded in jobs.items():
                    split = segmentation_split(self.folds, excluded, seed=42)
                    used = set(split["train"]) | set(split["val"])
                    self.assertTrue(split["train"])
                    self.assertTrue(split["val"])
                    self.assertFalse(set(split["train"]) & set(split["val"]))
                    self.assertEqual({self.folds[case] for case in used}, {0, 1, 2} - {target, outer})

    def test_symmetric_training_jobs_can_share_a_checkpoint(self):
        jobs = {
            excluded
            for outer in range(3)
            for _, excluded in mask_jobs(self.folds, outer)
        }
        paths = {checkpoint_dir(Path("run"), excluded) for excluded in jobs}
        self.assertEqual(len(paths), 6)

    def test_checkpoint_with_an_outer_test_patient_in_validation_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            split = segmentation_split(self.folds, (0, 1), seed=42)
            split["val"].append("case-0-0")
            (folder / "split.json").write_text(json.dumps(split))
            (folder / "best_model.pt").touch()
            with self.assertRaisesRegex(ValueError, "training or validation"):
                validate_checkpoint(folder, self.folds, (0, 1))


if __name__ == "__main__":
    unittest.main()
