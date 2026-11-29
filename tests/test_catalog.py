import re
from collections.abc import Callable

import pytest

from oodmatbench.catalog import (
    BENCHMARK_VERSION,
    MODELS,
    aggregate,
    canonical_dataset,
    canonical_metric,
    canonical_set,
    canonical_split,
    model_order,
)


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("matbench_jdft2d", "jdft2d"),
        ("matbench_log_gvrh", "log_gvrh"),
        ("gvrh", "log_gvrh"),
        ("kvrh", "log_kvrh"),
        (" Matbench_MP_E_Form ", "mp_e_form"),
        ("matbench_dielectric", "dielectric"),
    ],
)
def test_canonical_dataset(label: str, expected: str) -> None:
    assert canonical_dataset(label) == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Random", "random"),
        ("index", "random"),
        ("Composition Split", "composition"),
        ("sgnum Split", "sgnum"),
        ("Element Split", "elements"),
        ("elements", "elements"),
        ("PT Groups Split", "ptgroups"),
        ("periodictablegroups", "ptgroups"),
        ("PT Rows Split", "ptrows"),
        ("Crystalsys Split", "crystalsys"),
    ],
)
def test_canonical_split(label: str, expected: str) -> None:
    assert canonical_split(label) == expected


def test_canonical_set_metric_model() -> None:
    assert canonical_set("Train ") == "train"
    assert canonical_set("Validation") == "val"
    assert canonical_metric("R2") == "r2"
    assert canonical_metric("R²") == "r2"
    assert canonical_metric("RMSE") == "rmse"


@pytest.mark.parametrize(
    ("func", "label"),
    [
        (canonical_dataset, "matbench_steels"),
        (canonical_split, "Split"),
        (canonical_split, "cluster"),
        (canonical_set, "holdout"),
        (canonical_metric, "MSE"),
    ],
)
def test_unknown_labels_raise(func: Callable[[str], str], label: str) -> None:
    with pytest.raises(ValueError, match="unknown"):
        func(label)


def test_aggregate_cells() -> None:
    assert not aggregate("jdft2d", "random")
    assert aggregate("jdft2d", "pointgroup")
    assert aggregate("perovskites", "sgnum")
    assert not aggregate("perovskites", "pointgroup")


def test_model_order() -> None:
    inputs = {"coGN": "structure", "Zeta": "composition", "Alpha": "structure"}
    inputs |= {"beta": "structure", "CrabNet": "composition"}
    assert model_order(inputs) == ["CrabNet", "coGN", "Zeta", "Alpha", "beta"]
    assert model_order(dict.fromkeys(MODELS, "structure")) == list(MODELS)
    assert model_order({}) == []


def test_benchmark_version() -> None:
    assert re.fullmatch(r"v\d+\.\d+", BENCHMARK_VERSION)
