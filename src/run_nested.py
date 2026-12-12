"""Generate fold-specific out-of-sample masks and shape features for downstream evaluation."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from tqdm import tqdm

from extract_features import extract_case
from nested_folds import checkpoint_dir, feature_path, mask_jobs, validate_checkpoint
from predict import predict_cases
from train import train_segmentation


def run(args):
    brats_dir = args.brats_dir.expanduser().resolve()
    slices_dir = args.slices_dir.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    names_file = brats_dir / "name_mapping.csv"
    survival_file = brats_dir / "survival_info.csv"
    if not names_file.is_file() or not survival_file.is_file():
        raise FileNotFoundError(f"Expected name_mapping.csv and survival_info.csv in {brats_dir}")
    folds = json.loads((slices_dir.parent / "folds.json").read_text())
    outer_folds = sorted(set(folds.values()))
    jobs = {job for outer in outer_folds for job in mask_jobs(folds, outer)}
    if not jobs:
        raise ValueError("Nested evaluation requires patient folds.")
    labels = pd.read_csv(names_file).set_index("BraTS_2020_subject_ID")["Grade"]
    if not labels.index.is_unique or set(labels.index) != set(folds):
        raise ValueError("The case IDs in name_mapping.csv do not match the prepared folds.")

    config = {
        "brats_dir": str(brats_dir), "slices_dir": str(slices_dir), "folds": folds,
        "epochs": args.epochs, "seed": args.seed, "crop": args.crop, "size": args.size,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock, TemporaryDirectory(dir=run_dir) as work:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(work)
        manifest = run_dir / "run.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError(f"{run_dir} already contains a different experiment. Choose a new --run-dir.")
        else:
            if any(run_dir.glob("exclude-*")):
                raise ValueError(f"{run_dir} has checkpoints without a run manifest.")
            (work / "run.json").write_text(json.dumps(config, indent=2))
            (work / "run.json").replace(manifest)

        # A pair of excluded folds is shared by two outer splits. Fit it only once.
        for target, excluded in sorted(jobs, key=lambda job: (len(job[1]), job[1], job[0])):
            folder = checkpoint_dir(run_dir, excluded)
            if not folder.exists():
                trained = work / folder.name
                train_segmentation(folds, excluded, slices_dir, trained, args.epochs, args.seed)
                validate_checkpoint(trained, folds, excluded)
                trained.rename(folder)
            validate_checkpoint(folder, folds, excluded)

            output = feature_path(folder, target)
            if output.exists():
                continue
            cases = sorted(case for case, fold in folds.items() if fold == target)
            masks_dir = folder / f"masks-fold{target}"
            predict_cases(brats_dir, cases, folder / "best_model.pt", masks_dir, args.crop, args.size)
            rows = [
                {**extract_case(brats_dir / case, masks_dir, shape_only=True), "grade": labels.loc[case]}
                for case in tqdm(cases, desc=f"shape features, folds {excluded} → {target}")
            ]
            staged = work / output.name
            pd.DataFrame(rows).to_csv(staged, index=False)
            staged.replace(output)

    print(f"Nested shape features ready in {run_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brats-dir", required=True, type=Path)
    parser.add_argument("--slices-dir", type=Path, default=Path("data/nested/slices"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/nested"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crop", type=int, default=192)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Nested evaluation setup failed: {error}\n")


if __name__ == "__main__":
    main()
