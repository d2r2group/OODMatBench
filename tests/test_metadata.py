"""Tests of `oodmatbench.metadata` and its JSON Schema copy `schemas/metadata.schema.json`."""

import datetime as dt
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from oodmatbench import metadata

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
SCHEMA = json.loads((ROOT / "schemas" / "metadata.schema.json").read_text())
VALIDATOR = jsonschema.Draft7Validator(SCHEMA, format_checker=jsonschema.FormatChecker())


TRAINING = {"loss": "MAE", "optimizer": "Adam", "epochs": 800, "batch_size": "64"}


def _meta(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "coGN",
        "input": "structure",
        "submitted_by": [{"name": "A. Author", "orcid": "0000-0002-1825-009X"}],
        "description": "d",
        "hardware": "h",
        "train_time": "t",
        "license": "MIT",
        "tuning": "none",
        "model_code": "https://github.com/o/r",
        "training_code": {"location": "hpc/coGN/", "notes": "n"},
        "paper": "10.1039/D4DD00018H",
        "date": "2026-11-21",
        "training_data": {"external_data": False, "declaration": "none"},
        "config": {k: "x" for k in metadata.CONFIG_KEYS} | {"training": TRAINING},
        "matbench": {"reference": "matbench_v0.1_coGN", "deviations": "none"},
        "n_params": None,
        "predictions": {
            "source": "s",
            "id_mapping": "i",
            "y_std": "none",
            "train_set": "zenodo",
            "missing": "none",
        },
        "verified": None,
    }
    return base | kw


def _sub(key: str, **kw: Any) -> dict[str, Any]:
    """`_meta()` with `kw` merged into its mapping `key`."""
    return _meta(**{key: {**_meta()[key], **kw}})


VERIFIED = {
    "by": "M",
    "date": "2026-11-22",
    "cells": ["jdft2d/random"],
    "max_abs_delta": 1e-4,
    "note": "n",
}


def _json(meta: Any) -> Any:
    """`meta` as a JSON document reads it (dates as ISO strings)."""
    return json.loads(json.dumps(meta, default=str))


def test_valid() -> None:
    metadata.validate(_meta(), "coGN")
    metadata.validate(_meta(verified=VERIFIED), "coGN")
    metadata.validate(_meta(verified={**VERIFIED, "cells": "all"}), "coGN")
    metadata.validate(_meta(date=dt.date(2026, 11, 21), paper=None), "coGN")
    metadata.validate(_meta(submitted_by=[{"name": "B"}]), "coGN")
    metadata.validate(_meta(model_code=None, training_code=None), "coGN")
    metadata.validate(_meta(training_code={"location": "10.5281/zenodo.17"}), "coGN")
    metadata.validate(_sub("config", training={"loss": "l", "optimizer": "o", "warmup": 5}), "coGN")


# Broken metadata that both the validator and the JSON Schema reject.
BROKEN: list[tuple[Any, str]] = [
    ([], "not a mapping"),
    ({k: v for k, v in _meta().items() if k != "training_code"}, "missing keys"),
    ({k: v for k, v in _meta().items() if k != "training_data"}, "missing keys"),
    (_meta(extra=1), "unknown keys"),
    (_meta(seed=42), "unknown keys"),
    (_meta(name="bad name"), "not the directory's model name"),
    (_meta(input="graph"), "input"),
    (_meta(submitted_by=[]), "submitted_by must be a non-empty list"),
    (_meta(submitted_by=[{"orcid": "0000-0002-1825-009X"}]), "entry needs a name"),
    (_meta(submitted_by=[{"name": "A", "email": "x"}]), "entry needs a name"),
    (_meta(submitted_by=[{"name": "A", "orcid": "12345"}]), "orcid"),
    (_meta(hardware=3), "hardware must be non-empty"),
    (_meta(license=" "), "license must be non-empty"),
    (_meta(tuning=""), "tuning must be non-empty"),
    (_meta(model_code="github.com/o/r"), "model_code must be an http"),
    (_meta(training_code="hpc/coGN/"), "training_code needs key location"),
    (_meta(training_code={"notes": "n"}), "training_code needs key location"),
    (_sub("training_code", commit="abc1234"), "training_code has unknown keys"),
    (_sub("training_code", notes=" "), "training_code.notes must be"),
    (_sub("training_code", location="https://github.com/o/r"), "Zenodo DOI"),
    (_sub("training_code", location="/abs/path"), "Zenodo DOI"),
    (_sub("training_code", location="hpc/../../etc"), "Zenodo DOI"),
    (_meta(paper="doi:10.1/x"), "paper must be a DOI"),
    (_meta(date="21.11.2026"), "date must be an ISO date"),
    (_meta(date="2026-13-01"), "date must be an ISO date"),
    (_meta(training_data={"external_data": False}), "training_data needs keys"),
    (_sub("training_data", external_data="no"), "external_data must be true or false"),
    (_sub("training_data", declaration=""), "declaration must be 'none' or"),
    (_meta(config={}), "config must be"),
    (_meta(config={"epochs": "800"}), "config misses keys"),
    (_meta(config={k: None for k in metadata.CONFIG_KEYS}), "config.representation must be"),
    (_sub("config", notes=3), "config.notes must be"),
    (_sub("config", training="MAE, Adam"), "config.training needs keys"),
    (_sub("config", training={"loss": "MAE"}), "config.training needs keys"),
    (_sub("config", training={**TRAINING, "epochs": 0}), "config.training.epochs must be"),
    (_sub("config", training={**TRAINING, "batch_size": ""}), "config.training.batch_size"),
    (_meta(matbench=None), "matbench needs keys"),
    (_meta(matbench={"reference": "matbench_v0.1_coGN"}), "matbench needs keys"),
    (_sub("matbench", deviations=""), "deviations must be"),
    (_meta(n_params=1.5), "n_params must be an integer"),
    (_meta(predictions={"source": "s"}), "predictions needs keys"),
    (_sub("predictions", source=""), "predictions.source must be"),
    (_sub("predictions", train_set="s3"), "train_set not in"),
    (_sub("predictions", missing=" "), "missing must be"),
    (_meta(verified={"by": "M"}), "verified needs keys"),
    (_meta(verified={k: v for k, v in VERIFIED.items() if k != "note"}), "verified needs keys"),
    (_meta(verified={**VERIFIED, "seen": True}), "verified has unknown keys"),
    (_meta(verified={**VERIFIED, "date": "soon"}), "verified.date an ISO date"),
    (_meta(verified={**VERIFIED, "cells": []}), "verified.cells"),
    (_meta(verified={**VERIFIED, "cells": ["jdft2d/rows"]}), "verified.cells"),
    (_meta(verified={**VERIFIED, "max_abs_delta": -1}), "max_abs_delta"),
]


@pytest.mark.parametrize(("meta", "match"), BROKEN)
def test_rejects(meta: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        metadata.validate(meta, "coGN")


@pytest.mark.parametrize(("meta", "match"), BROKEN)
def test_schema_rejects_the_same(meta: Any, match: str) -> None:
    assert not VALIDATOR.is_valid(_json(meta)), match


@pytest.mark.parametrize(
    "path", sorted(MODELS_DIR.glob("*/metadata.yml")), ids=lambda p: p.parent.name
)
def test_models_pass_validator_and_schema(path: Path) -> None:
    raw = yaml.safe_load(path.read_text())
    metadata.validate(raw, path.parent.name)
    VALIDATOR.validate(_json(raw))
    loaded = metadata.load(MODELS_DIR, path.parent.name)
    assert loaded == _json(raw)  # load returns dates as ISO strings
    VALIDATOR.validate(loaded)


def test_schema_accepts_the_valid_examples() -> None:
    for meta in (
        _meta(),
        _meta(verified=VERIFIED),
        _meta(verified={**VERIFIED, "cells": "all"}),
        _meta(paper=None, submitted_by=[{"name": "B"}]),
        _meta(model_code=None, training_code=None),
        _meta(training_code={"location": "10.5281/zenodo.17"}),
    ):
        VALIDATOR.validate(meta)


@pytest.mark.parametrize(
    ("meta", "model", "match"),
    [
        (_meta(), "CrabNet", "not the directory's model name"),
        (_meta(name="Mystery"), "coGN", "not the directory's model name"),
        (_sub("matbench", reference="matbench_v0.1_coNGN"), "coGN", "matbench.reference"),
        (_sub("matbench", reference=None), "coGN", "matbench.reference"),
    ],
)
def test_validator_only_rules(meta: Any, model: str, match: str) -> None:
    """Rules the JSON Schema cannot express (it accepts these)."""
    with pytest.raises(ValueError, match=match):
        metadata.validate(meta, model)
    assert VALIDATOR.is_valid(_json(meta))


def test_models_outside_the_catalog() -> None:
    meta = _meta(name="Zeta", matbench={"reference": None, "deviations": "none"})
    metadata.validate(meta, "Zeta")
    metadata.validate(_sub("matbench", reference="matbench_v0.1_Zeta") | {"name": "Zeta"}, "Zeta")
    with pytest.raises(ValueError, match=r"matbench_v0\.1_<name> or null"):
        metadata.validate({**meta, "matbench": {"reference": "zeta", "deviations": "x"}}, "Zeta")


def test_submission_rules() -> None:
    sub = _meta(
        name="Zeta",
        matbench={"reference": None, "deviations": "none"},
        training_code={"location": "models/Zeta/train.py"},
    )
    metadata.validate(sub, "Zeta", submission=True)
    metadata.validate(
        {**sub, "training_code": {"location": "10.5281/zenodo.17"}}, "Zeta", submission=True
    )
    cases = [
        ({**sub, "verified": VERIFIED}, "Zeta", "verified is set by a maintainer"),
        ({**sub, "training_code": None}, "Zeta", "training_code is required"),
        ({**sub, "training_code": {"location": "hpc/Zeta/"}}, "Zeta", "inside models/Zeta/"),
        ({**sub, "training_code": {"location": "models/Eta/x.py"}}, "Zeta", "inside models/Zeta/"),
        (_meta(), "coGN", "taken by a catalog model"),
        (  # case variants collide on case-insensitive file systems
            {**sub, "name": "COGN", "training_code": {"location": "models/COGN/train.py"}},
            "COGN",
            "taken by a catalog model",
        ),
    ]
    for meta, model, match in cases:
        metadata.validate(meta, model)  # fine for a curated model
        with pytest.raises(ValueError, match=match):
            metadata.validate(meta, model, submission=True)


def test_catalog_training_code_exists() -> None:
    """The catalog models' `training_code` paths are in this repository (`oodmatbench validate
    --curated` checks the same)."""
    for path in MODELS_DIR.glob("*/metadata.yml"):
        code = yaml.safe_load(path.read_text())["training_code"]
        if code and not code["location"].startswith("10.5281/"):
            assert (ROOT / code["location"]).exists(), path.parent.name


def test_load(tmp_path: Path) -> None:
    (tmp_path / "coGN").mkdir()
    (tmp_path / "coGN" / "metadata.yml").write_text(
        yaml.safe_dump(
            _meta(date=dt.date(2026, 11, 21), verified={**VERIFIED, "date": dt.date(2026, 11, 22)})
        )
    )
    assert metadata.load(tmp_path, "coGN") == _meta(verified=VERIFIED)
    (tmp_path / "coGN" / "metadata.yml").write_text(yaml.safe_dump(_meta(input="x")))
    with pytest.raises(ValueError, match="input"):
        metadata.load(tmp_path, "coGN")


def test_schema_lists_the_training_keys() -> None:
    training = SCHEMA["properties"]["config"]["properties"]["training"]
    assert training["required"] == list(metadata.TRAINING_KEYS)
    assert set(training["properties"]) == {*metadata.TRAINING_KEYS, *metadata.TRAINING_OPTIONAL}
