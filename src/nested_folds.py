"""Define which patients each segmentation model may see."""

import json
from pathlib import Path
import random


def mask_jobs(folds, outer):
    """For each target fold, give the folds its segmenter must exclude."""
    ids = sorted(set(folds.values()))
    if len(ids) < 3 or outer not in ids:
        raise ValueError("Nested evaluation requires at least three folds and a valid outer fold.")
    return [(target, tuple(sorted({outer, target}))) for target in ids]


def checkpoint_dir(run_dir, excluded):
    suffix = "-".join(str(fold) for fold in sorted(excluded))
    return Path(run_dir) / f"exclude-{suffix}"


def segmentation_split(folds, excluded, seed):
    cases = sorted(case for case, fold in folds.items() if fold not in excluded)
    if len(cases) < 2:
        raise ValueError("Segmentation needs at least one patient each for training and validation.")
    random.Random(seed).shuffle(cases)
    n_val = max(1, len(cases) // 10)
    return {
        "train": sorted(cases[n_val:]),
        "val": sorted(cases[:n_val]),
        "excluded_folds": sorted(excluded),
    }


def validate_checkpoint(folder, folds, excluded):
    folder = Path(folder)
    if not (folder / "best_model.pt").is_file() or not (folder / "split.json").is_file():
        raise FileNotFoundError(f"Missing completed segmentation checkpoint in {folder}")
    split = json.loads((folder / "split.json").read_text())
    train, val = split["train"], split["val"]
    allowed = {case for case, fold in folds.items() if fold not in excluded}
    if (split.get("excluded_folds") != sorted(excluded) or not train or not val
            or set(train) | set(val) != allowed or len(train) + len(val) != len(allowed)):
        raise ValueError(f"{folder} has an invalid segmentation training or validation split.")


def feature_path(folder, target):
    return Path(folder) / f"features-fold{target}.csv"
