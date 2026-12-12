"""Read automatic-mask features only from segmenters eligible for this outer split."""

import pandas as pd

from modeling import load_features
from nested_folds import checkpoint_dir, feature_path, mask_jobs, validate_checkpoint


def load_outer_features(run_dir, folds, outer, expert):
    if not expert.index.is_unique or set(expert.index) != set(folds):
        raise ValueError("Expert features must contain exactly one row for each folded patient.")

    frames = []
    for target, excluded in mask_jobs(folds, outer):
        folder = checkpoint_dir(run_dir, excluded)
        validate_checkpoint(folder, folds, excluded)
        path = feature_path(folder, target)
        table = load_features(path).set_index("case")
        expected = {case for case, fold in folds.items() if fold == target}
        if not table.index.is_unique or set(table.index) != expected:
            raise ValueError(f"{path} must contain exactly the patients of fold {target}.")
        if not table["grade"].eq(expert.loc[table.index, "grade"]).all():
            raise ValueError(f"{path} has inconsistent grade labels.")
        frames.append(table)

    auto = pd.concat(frames).reindex(index=expert.index, columns=expert.columns)
    # When a mask has no enhancing region, it has no enhancing shape features.
    et_shape = [column for column in auto.columns if column.startswith("ET_shape_")]
    auto[et_shape] = auto[et_shape].fillna(0.0)
    return auto
