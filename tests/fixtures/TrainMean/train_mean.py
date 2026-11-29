"""Training code of the TrainMean fixture (`metadata.yml` `training_code`): writes its predictions,
each split's mean training target for every canonical val/test ID (computed as
`oodmatbench.scoring.load_split` does). `tests/test_dummy_submission.py` runs it on a copy."""

from pathlib import Path

import pandas as pd

from oodmatbench import predictions, scoring, targets
from oodmatbench.catalog import DATASETS, SPLITS


def write_predictions(model_dir: Path, splits_dir: Path, targets_dir: Path) -> None:
    """Write `model_dir/predictions/` from `splits_dir` and `targets_dir`."""
    for d in DATASETS:
        y = targets.read_targets(targets.target_path(targets_dir, d)).set_index("mat_id")["y_true"]
        for s in SPLITS:
            ids = {
                part: (splits_dir / d / s / f"{part}_ids.txt").read_text().splitlines()
                for part in ("train", *scoring.SCORED_SETS)
            }
            mean = float(y.loc[ids["train"]].mean())
            df = pd.DataFrame(
                [(i, part, mean) for part in scoring.SCORED_SETS for i in ids[part]],
                columns=list(predictions.COLUMNS),
            )
            predictions.write(
                df, predictions.prediction_path(model_dir.parent, model_dir.name, d, s)
            )
