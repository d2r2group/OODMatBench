"""Model metadata: `models/<model>/metadata.yml`, schema v1 (`SCHEMA_VERSION`; JSON Schema copy:
`schemas/metadata.schema.json`, kept in step by the tests).

Keys (`validate` checks them; no others are allowed at the top level):

- `name`: the directory name (`NAME_PATTERN`); catalog models (`catalog.MODELS`) and submitted
  ones alike;
- `input`: `composition` or `structure`;
- `submitted_by`: who added the model to OODMatBench (not the model's authors, who are in
  `paper`): non-empty list of {`name`, optional `orcid` (`0000-0000-0000-000X`)};
- `description`, `hardware`, `train_time`, `license`, `tuning`: free text (`train_time` points
  to `runs.csv` where per-run times are archived, else says why there are none; `license` is that
  of `model_code` (else of `training_code`), an SPDX identifier where there is one; `tuning` says
  how hyperparameters were chosen, which may use only each split's train and val sets);
- `model_code`: http(s) URL of the model's official implementation, or null;
- `training_code`: the code that made these predictions: {`location`, optional `notes`}, where
  `location` is a Zenodo DOI (`10.5281/zenodo.<n>`) or a path in this repository (a submission:
  inside its own `models/<name>/`, checked to exist by `oodmatbench validate`); null only for a
  catalog model whose code is not public;
- `paper`: DOI of the model's paper (`10.xxxx/...`), or null;
- `date`: ISO date (YYYY-MM-DD) the predictions were made or received;
- `training_data`: mapping with `external_data` (bool) and `declaration`: `none`
  (`DECLARATION_NONE`) if the model uses nothing beyond each split's train/val sets, else what
  else it uses. `external_data` is true if the model was trained or pretrained on labels or
  structures from outside the split's train/val sets that may overlap the test materials (e.g. a
  universal interatomic potential trained on MPtrj); pretrained element embeddings without target
  labels (CrabNet's mat2vec) are declared but false. External-data models are ranked separately
  (`oodmatbench.leaderboard`);
- `config`: mapping of the settings with at least the keys of `CONFIG_KEYS` (the paper's model
  table), plus any others; text values (`representation` starts with the kind of input, e.g.
  "crystal graph: ...", then the details), except `training`: a mapping with at least
  `TRAINING_KEYS`, optionally `TRAINING_OPTIONAL` and any others, each text or a positive integer;
- `matbench`: mapping with `reference` (the model's Matbench v0.1 entry: for catalog models the
  one in `catalog.MATBENCH_REFERENCES`, else `matbench_v0.1_<name>` or null) and `deviations`
  (free text: how the runs differ from that entry, "none" if they don't);
- `n_params`: integer, or null when not recorded;
- `predictions`: mapping with `source`, `id_mapping`, `y_std` (text), `train_set` (`zenodo` or
  `not archived`) and `missing`: `none` (`MISSING_NONE`) if the model predicts every canonical
  ID, else a sentence saying which IDs it does not predict and why (scored with the train-mean
  fallback, `oodmatbench.predictions`); a maintainer judges whether the reason is valid;
- `verified`: null, or set by a maintainer who reran the model's training code and reproduced
  its predictions: {`by`, `date`, `cells` (`all` or a list of `dataset/split`), `max_abs_delta`
  (largest |Δ y_pred| found, target units), `note` (a short comment for the model page)}. A
  submission must leave it null.

`load` returns the mapping with dates as ISO strings (YAML reads unquoted dates as dates).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from oodmatbench import catalog
from oodmatbench.catalog import DATASETS, MATBENCH_REFERENCES, MODELS, SPLITS

SCHEMA_VERSION = 1
INPUTS = catalog.INPUTS
NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}"
ORCID_PATTERN = r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]"
DOI_PATTERN = r"10\.\d{4,9}/\S+"
URL_PATTERN = r"https?://\S+"
ZENODO_PATTERN = r"10\.5281/zenodo\.\d+"
PATH_PATTERN = r"(?!/)(?!.*(?:^|/)\.\.(?:/|$))[A-Za-z0-9._+/-]+"  # relative, no `..`
REFERENCE_PATTERN = r"matbench_v0\.1_\S+"
TEXT_KEYS = ("description", "hardware", "train_time", "license", "tuning")
PREDICTION_KEYS = ("source", "id_mapping", "y_std", "train_set", "missing")
TRAIN_SETS = ("zenodo", "not archived")
MISSING_NONE = "none"
DECLARATION_NONE = "none"
VERIFIED_ALL = "all"
CONFIG_KEYS = ("representation", "architecture", "training", "selection")
TRAINING_KEYS = ("loss", "optimizer")
TRAINING_OPTIONAL = ("target_scaling", "learning_rate", "epochs", "batch_size")
KEYS = (
    "name",
    "input",
    "submitted_by",
    *TEXT_KEYS,
    "model_code",
    "training_code",
    "paper",
    "date",
    "training_data",
    "config",
    "matbench",
    "n_params",
    "predictions",
    "verified",
)


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _date(value: Any) -> bool:
    """Whether `value` is a date or an ISO date string (YYYY-MM-DD)."""
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        return True
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _mapping(meta: Mapping[str, Any], key: str, keys: tuple[str, ...], model: str) -> Any:
    """`meta[key]`, `ValueError` unless it is a mapping with at least `keys`."""
    value = meta[key]
    if not isinstance(value, dict) or set(keys) - set(value):
        raise ValueError(f"{model}: {key} needs keys {list(keys)}")
    return value


def _validate_verified(v: Any, model: str) -> None:
    required = {"by", "date", "cells", "max_abs_delta", "note"}
    if not isinstance(v, dict) or required - set(v):
        raise ValueError(f"{model}: verified needs keys {sorted(required)} (or is null)")
    if set(v) - required:
        raise ValueError(f"{model}: verified has unknown keys {sorted(set(v) - required)}")
    if not _text(v["by"]) or not _date(v["date"]):
        raise ValueError(f"{model}: verified.by must be text and verified.date an ISO date")
    cells = v["cells"]
    valid = {f"{d}/{s}" for d in DATASETS for s in SPLITS}
    if cells != VERIFIED_ALL and (
        not isinstance(cells, list) or not cells or not set(cells) <= valid
    ):
        raise ValueError(f"{model}: verified.cells must be {VERIFIED_ALL!r} or dataset/split list")
    delta = v["max_abs_delta"]
    if isinstance(delta, bool) or not isinstance(delta, int | float) or not delta >= 0:
        raise ValueError(f"{model}: verified.max_abs_delta must be a number >= 0")
    if not _text(v["note"]):
        raise ValueError(f"{model}: verified.note must be non-empty text")


def validate(meta: Any, model: str, *, submission: bool = False) -> None:
    """Raise `ValueError` if `meta` (a parsed metadata.yml of `model`) breaks the schema.

    With `submission` (a model submitted by pull request), also require `training_code` in a
    Zenodo DOI or inside `models/<model>/`, a name outside `catalog.MODELS` (ignoring letter case)
    and `verified` null (only a maintainer sets it).
    """
    if not isinstance(meta, dict):
        raise ValueError(f"{model}: metadata is not a mapping")
    missing = set(KEYS) - set(meta)
    if missing:
        raise ValueError(f"{model}: missing keys {sorted(missing)}")
    unknown = set(meta) - set(KEYS)
    if unknown:
        raise ValueError(f"{model}: unknown keys {sorted(unknown)}")
    if meta["name"] != model or not re.fullmatch(NAME_PATTERN, model):
        raise ValueError(f"{model}: name {meta['name']!r} is not the directory's model name")
    if meta["input"] not in INPUTS:
        raise ValueError(f"{model}: input {meta['input']!r} not in {INPUTS}")
    people = meta["submitted_by"]
    if not isinstance(people, list) or not people:
        raise ValueError(f"{model}: submitted_by must be a non-empty list")
    for a in people:
        if not isinstance(a, dict) or not _text(a.get("name")) or set(a) - {"name", "orcid"}:
            raise ValueError(
                f"{model}: each submitted_by entry needs a name, plus optionally an orcid only"
            )
        if "orcid" in a and not (
            isinstance(a["orcid"], str) and re.fullmatch(ORCID_PATTERN, a["orcid"])
        ):
            raise ValueError(
                f"{model}: submitted_by orcid {a['orcid']!r} is not 0000-0000-0000-000X"
            )
    for key in TEXT_KEYS:
        if not _text(meta[key]):
            raise ValueError(f"{model}: {key} must be non-empty text")
    url = meta["model_code"]
    if url is not None and not (isinstance(url, str) and re.fullmatch(URL_PATTERN, url)):
        raise ValueError(f"{model}: model_code must be an http(s) URL or null")
    code = meta["training_code"]
    if code is not None:
        if not isinstance(code, dict) or "location" not in code:
            raise ValueError(f"{model}: training_code needs key location (or is null)")
        if set(code) - {"location", "notes"}:
            raise ValueError(f"{model}: training_code has unknown keys")
        loc = code["location"]
        if not isinstance(loc, str) or not (
            re.fullmatch(ZENODO_PATTERN, loc) or re.fullmatch(PATH_PATTERN, loc)
        ):
            raise ValueError(
                f"{model}: training_code.location must be a Zenodo DOI (10.5281/zenodo.<n>) "
                "or a path in this repository"
            )
        if "notes" in code and not _text(code["notes"]):
            raise ValueError(f"{model}: training_code.notes must be non-empty text")
    paper = meta["paper"]
    if paper is not None and not (isinstance(paper, str) and re.fullmatch(DOI_PATTERN, paper)):
        raise ValueError(f"{model}: paper must be a DOI (10.xxxx/...) or null")
    if not _date(meta["date"]):
        raise ValueError(f"{model}: date must be an ISO date (YYYY-MM-DD)")
    td = _mapping(meta, "training_data", ("external_data", "declaration"), model)
    if set(td) - {"external_data", "declaration"}:
        raise ValueError(f"{model}: training_data has unknown keys")
    if not isinstance(td["external_data"], bool):
        raise ValueError(f"{model}: training_data.external_data must be true or false")
    if not _text(td["declaration"]):
        raise ValueError(
            f"{model}: training_data.declaration must be {DECLARATION_NONE!r} or non-empty text"
        )
    if not isinstance(meta["config"], dict) or not meta["config"]:
        raise ValueError(f"{model}: config must be a non-empty mapping")
    missing = set(CONFIG_KEYS) - set(meta["config"])
    if missing:
        raise ValueError(f"{model}: config misses keys {sorted(missing)}")
    for key, value in meta["config"].items():
        if key != "training" and not _text(value):
            raise ValueError(f"{model}: config.{key} must be non-empty text")
    training = meta["config"]["training"]
    if not isinstance(training, dict) or set(TRAINING_KEYS) - set(training):
        raise ValueError(f"{model}: config.training needs keys {list(TRAINING_KEYS)}")
    for key, value in training.items():
        if not (
            _text(value) or (isinstance(value, int) and not isinstance(value, bool) and value > 0)
        ):
            raise ValueError(f"{model}: config.training.{key} must be text or a positive integer")
    mb = _mapping(meta, "matbench", ("reference", "deviations"), model)
    ref = mb["reference"]
    if model in MODELS:
        if ref != MATBENCH_REFERENCES.get(model):
            raise ValueError(
                f"{model}: matbench.reference {ref!r} is not "
                f"{MATBENCH_REFERENCES.get(model)!r} (catalog.MATBENCH_REFERENCES)"
            )
    elif ref is not None and not (isinstance(ref, str) and re.fullmatch(REFERENCE_PATTERN, ref)):
        raise ValueError(f"{model}: matbench.reference must be matbench_v0.1_<name> or null")
    if not _text(mb["deviations"]):
        raise ValueError(f"{model}: matbench.deviations must be non-empty text")
    n = meta["n_params"]
    if n is not None and (not isinstance(n, int) or isinstance(n, bool)):
        raise ValueError(f"{model}: n_params must be an integer or null")
    preds = _mapping(meta, "predictions", PREDICTION_KEYS, model)
    for key in ("source", "id_mapping", "y_std"):
        if not _text(preds[key]):
            raise ValueError(f"{model}: predictions.{key} must be non-empty text")
    if preds["train_set"] not in TRAIN_SETS:
        raise ValueError(f"{model}: predictions.train_set not in {TRAIN_SETS}")
    if not _text(preds["missing"]):
        raise ValueError(f"{model}: predictions.missing must be {MISSING_NONE!r} or a sentence")
    if meta["verified"] is not None:
        _validate_verified(meta["verified"], model)
    if submission:
        if model.lower() in {m.lower() for m in MODELS}:
            raise ValueError(f"{model}: name is taken by a catalog model")
        if code is None:
            raise ValueError(f"{model}: training_code is required for a submission")
        loc = code["location"]
        if not (re.fullmatch(ZENODO_PATTERN, loc) or loc.startswith(f"models/{model}/")):
            raise ValueError(
                f"{model}: training_code.location must be a Zenodo DOI or inside models/{model}/"
            )
        if meta["verified"] is not None:
            raise ValueError(f"{model}: verified is set by a maintainer; leave it null")


def _iso_dates(value: Any) -> Any:
    """`value` with every date (at any depth) as its ISO string."""
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _iso_dates(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_iso_dates(v) for v in value]
    return value


def load(models: Path, model: str, *, submission: bool = False) -> dict[str, Any]:
    """Read and validate `models/<model>/metadata.yml` (dates as ISO strings)."""
    meta = yaml.safe_load((models / model / "metadata.yml").read_text())
    validate(meta, model, submission=submission)
    assert isinstance(meta, dict)
    return dict(_iso_dates(meta))
