"""Coverage rule of a submission: `models/<name>/predictions/` must cover the full grid.

A ranked model has a prediction file for every (dataset, split) of the catalog, each file passes
the prediction schema (`predictions.validate`), has no train rows (train predictions are optional
and go to Zenodo, not git) and predicts only canonical val/test IDs of its set, and in every
(dataset, split, set) the IDs it leaves to the train-mean fallback stay within
`predictions.MAX_FALLBACK` and `MAX_FALLBACK_N`. `metadata.yml` `predictions.missing` is `none`
exactly when no ID is missing; otherwise it is a sentence saying which materials are skipped and
why, and `missing_markdown` lists them (with compositions) for the maintainer who judges that
reason.

`check_coverage` collects every problem instead of stopping at the first, so one run reports all
of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from oodmatbench import predictions, targets
from oodmatbench.catalog import DATASETS, SPLITS
from oodmatbench.metadata import MISSING_NONE
from oodmatbench.scoring import DEFAULT_MODELS, SCORED_SETS
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

LISTED_IDS = 50  # missing IDs listed per set in `missing_markdown` (the count is always given)
# submitter text quoted in a comment: HTML entities stop tags and @mentions
_ESCAPES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;", "@": "&#64;"})


def quote_text(text: str) -> str:
    """Submitter `text` safe to show inline in a PR comment: on one line, without HTML tags or
    @mentions."""
    return " ".join(text.split()).translate(_ESCAPES)


@dataclass(frozen=True)
class Gap:
    """Canonical IDs of one (dataset, split, set) without a prediction."""

    dataset: str
    split: str
    set: str
    n_canonical: int
    missing: tuple[str, ...]  # in ID file order


@dataclass
class Coverage:
    """Result of `check_coverage`: the gaps and every rule broken (empty `problems`: passes)."""

    model: str
    gaps: list[Gap] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def n_missing(self) -> int:
        return sum(len(g.missing) for g in self.gaps)


def check_coverage(
    model: str,
    missing_reason: str | None,
    *,
    models_dir: Path = DEFAULT_MODELS,
    splits_dir: Path = DEFAULT_SPLITS,
) -> Coverage:
    """Check `models_dir/<model>/predictions/` against the coverage rule (module docstring);
    `missing_reason` is the model's `metadata.yml` `predictions.missing` (None: unknown, e.g.
    invalid metadata, and not compared with the gaps)."""
    cov = Coverage(model)
    for dataset in DATASETS:
        for split in SPLITS:
            where = f"{dataset}/{split}"
            path = predictions.prediction_path(models_dir, model, dataset, split)
            if not path.is_file():
                cov.problems.append(f"{where}: no prediction file {path}")
                continue
            try:
                df = predictions.read(path)
            except (ValueError, OSError) as e:  # schema, CSV parsing, not gzip
                cov.problems.append(f"{where}: {path.name}: {e}")
                continue
            n_train = int((df["set"] == "train").sum())
            if n_train:
                cov.problems.append(
                    f"{where}: {n_train} train rows; leave train predictions out of the file "
                    "(only val and test rows are submitted)"
                )
            for s in SCORED_SETS:
                ids = (splits_dir / dataset / split / f"{s}_ids.txt").read_text().splitlines()
                got = set(df.loc[df["set"] == s, "mat_id"])
                stray = got - set(ids)
                if stray:
                    cov.problems.append(
                        f"{where} {s}: {len(stray)} IDs not in the canonical {s} set, e.g. "
                        f"{sorted(stray)[:5]}"
                    )
                missing = tuple(i for i in ids if i not in got)
                if not missing:
                    continue
                cov.gaps.append(Gap(dataset, split, s, len(ids), missing))
                try:
                    predictions.fill_missing(
                        pd.Series(1.0, index=sorted(got & set(ids))), ids, 0.0, where=f"{where} {s}"
                    )
                except ValueError as e:
                    cov.problems.append(str(e))
    if missing_reason is None:
        return cov
    none = missing_reason.strip() == MISSING_NONE
    if none and cov.gaps:
        cov.problems.append(
            f"predictions.missing is {MISSING_NONE!r}, but {cov.n_missing} canonical val/test IDs "
            f"in {len(cov.gaps)} sets have no prediction"
        )
    if not none and not cov.gaps and not cov.problems:
        cov.problems.append(
            f"predictions.missing gives a reason, but every canonical ID is predicted: "
            f"set it to {MISSING_NONE!r}"
        )
    return cov


def compositions(targets_dir: Path = targets.DEFAULT_OUT) -> dict[str, pd.Series]:
    """Dataset -> composition by `mat_id` (`data/targets/`)."""
    return {
        d: targets.read_targets(targets.target_path(targets_dir, d)).set_index("mat_id")[
            "composition"
        ]
        for d in DATASETS
    }


def missing_markdown(
    cov: Coverage,
    missing_reason: str,
    comps: Mapping[str, pd.Series],
    *,
    listed: int = LISTED_IDS,
) -> str:
    """Markdown section for the PR comment: the stated reason, a table of the sets with missing
    IDs (count, share) and, per set, the first `listed` missing IDs with their compositions (none
    if `listed` is 0)."""
    lines = ["### Missing predictions", ""]
    if not cov.gaps:
        return "\n".join([*lines, "Every canonical val/test ID is predicted.", ""])
    lines += [
        f"{cov.n_missing} canonical val/test IDs in {len(cov.gaps)} sets have no prediction and "
        "are scored with the split's mean training target.",
        "",
        f"Stated reason (`predictions.missing`): {quote_text(missing_reason)}",
        "",
        "| dataset | split | set | missing | of | share |",
        "|---|---|---|---:|---:|---:|",
    ]
    lines += [
        f"| {g.dataset} | {g.split} | {g.set} | {len(g.missing)} | {g.n_canonical} | "
        f"{len(g.missing) / g.n_canonical:.1%} |"
        for g in cov.gaps
    ]
    if listed <= 0:
        return "\n".join([*lines, ""])
    lines += ["", "<details><summary>Missing IDs with compositions</summary>", ""]
    for g in cov.gaps:
        comp = comps[g.dataset]
        shown = ", ".join(f"`{i}` {comp.get(i, '?')}" for i in g.missing[:listed])
        more = f" … and {len(g.missing) - listed} more" if len(g.missing) > listed else ""
        lines.append(f"- **{g.dataset}/{g.split} {g.set}**: {shown}{more}")
    lines += ["", "</details>", ""]
    return "\n".join(lines)
