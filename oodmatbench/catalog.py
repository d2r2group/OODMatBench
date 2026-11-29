"""Canonical names of the benchmark's datasets, splits, sets, metrics and models, and their aliases,
plus the benchmark version (`BENCHMARK_VERSION`), the splits whose test set duplicates another's
(`DUPLICATE_TEST_SETS`), which (dataset, split) cells feed the aggregates (`aggregate`), each
catalog model's published Matbench reference (`MATBENCH_REFERENCES`) and the display order of
models in and outside the catalog (`model_order`).

Every loader maps source labels (archive folder and file names, MatFold split names) through
`canonical_dataset` / `canonical_split`, so the rest of the package only sees canonical names.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

# Version of the benchmark's splits and canonical IDs: a change to either is a new major version,
# and results of different major versions are not comparable. The package version starts with it
# (`1.0.0b1`, `1.0.1`): code-only releases bump the patch number.
BENCHMARK_VERSION = "v1.0"


@dataclass(frozen=True)
class Dataset:
    """A Matbench regression task in the benchmark."""

    name: str
    matbench_name: str
    target: str
    unit: str


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in (
        Dataset("jdft2d", "matbench_jdft2d", "exfoliation_en", "meV/atom"),
        Dataset("phonons", "matbench_phonons", "last phdos peak", "cm^-1"),
        Dataset("log_gvrh", "matbench_log_gvrh", "log10 G_VRH", "log10(GPa)"),
        Dataset("log_kvrh", "matbench_log_kvrh", "log10 K_VRH", "log10(GPa)"),
        Dataset("perovskites", "matbench_perovskites", "e_form", "eV/cell"),
        Dataset("mp_gap", "matbench_mp_gap", "gap pbe", "eV"),
        Dataset("mp_e_form", "matbench_mp_e_form", "e_form", "eV/atom"),
    )
}

# Run by the group but not part of the benchmark: loaders skip these instead of failing on them.
DROPPED_DATASETS = frozenset({"dielectric"})
DROPPED_SPLITS = frozenset({"ptrows"})  # PT-rows split could not be generated

SPLITS: tuple[str, ...] = (
    "random",
    "composition",
    "chemsys",
    "sgnum",
    "pointgroup",
    "crystalsys",
    "elements",
    "ptgroups",
)
# (dataset, split) whose test set equals that of another split of the same dataset
# (data/splits/AUDIT.md). Perovskites have one space group per point group, so holding out P4mm
# holds out 4mm; train/val differ (random val draw). Reported per
# split but left out of aggregates over splits.
DUPLICATE_TEST_SETS: dict[tuple[str, str], str] = {("perovskites", "pointgroup"): "sgnum"}


def is_ood(split: str) -> bool:
    """Whether `split` is an OOD split (all but `random`)."""
    return split != "random"


def aggregate(dataset: str, split: str) -> bool:
    """Whether (dataset, split) feeds the aggregates: OOD and not a duplicate test set."""
    return is_ood(split) and (dataset, split) not in DUPLICATE_TEST_SETS


SETS: tuple[str, ...] = ("train", "val", "test")
METRICS: tuple[str, ...] = ("mae", "rmse", "r2")

# The curated models (display names, also the `models/<model>/` directory names), in display order:
# composition-only first. Submitted models outside the catalog follow them (`model_order`).
MODELS: tuple[str, ...] = (
    "CrabNet",
    "AMMExpress",
    "MEGNet",
    "SchNet",
    "CGCNN",
    "coGN",
    "coNGN",
    "ALIGNN",
)

# Each model's closest published Matbench v0.1 submission (folder of `benchmarks/` in
# github.com/materialsproject/matbench), the reference for the random-split sanity check
# (`oodmatbench.published`). AMMExpress (Magpie + 500-tree RF) maps to RF-SCM/Magpie, the same RF
# on Magpie features that adds Sine Coulomb matrix features on structure tasks; Automatminer express
# itself (featurization + AutoML) is not what was run.
MATBENCH_REFERENCES: dict[str, str] = {
    "CrabNet": "matbench_v0.1_CrabNet",
    "AMMExpress": "matbench_v0.1_rf",
    "MEGNet": "matbench_v0.1_MegNet_kgcnn_v2.1.0",
    "SchNet": "matbench_v0.1_SchNet_kgcnn_v2.1.0",
    "CGCNN": "matbench_v0.1_cgcnnv2019",
    "coGN": "matbench_v0.1_coGN",
    "coNGN": "matbench_v0.1_coNGN",
    "ALIGNN": "matbench_v0.1_alignn",
}

INPUTS: tuple[str, ...] = ("composition", "structure")


def model_order(inputs: Mapping[str, str]) -> list[str]:
    """Names of `inputs` (model -> input type, `INPUTS`) in display order: catalog models in
    `MODELS` order, then the others by input type (`INPUTS` order) and name."""
    known = [m for m in MODELS if m in inputs]
    others = sorted(set(inputs) - set(MODELS), key=lambda m: (INPUTS.index(inputs[m]), m))
    return known + others


_DATASET_ALIASES = {"gvrh": "log_gvrh", "kvrh": "log_kvrh"}
_SPLIT_ALIASES = {
    "index": "random",
    "element": "elements",
    "periodictablegroups": "ptgroups",
    "ptgroup": "ptgroups",
    "ptrow": "ptrows",
}
_SET_ALIASES = {"validation": "val"}
_METRIC_ALIASES = {"r²": "r2"}


def _key(label: str) -> str:
    """Lower-case `label` and drop spaces, underscores, hyphens and a trailing "split"."""
    key = re.sub(r"[\s_-]+", "", label.strip().lower())
    return key.removesuffix("split") or key


def canonical_dataset(label: str) -> str:
    """Map a dataset label (`matbench_log_gvrh`, `gvrh`, ...) to its canonical name.

    Returns names in `DROPPED_DATASETS` as well; raises `ValueError` for unknown labels.
    """
    key = label.strip().lower().removeprefix("matbench_")
    key = _DATASET_ALIASES.get(key, key)
    if key in DATASETS or key in DROPPED_DATASETS:
        return key
    raise ValueError(f"unknown dataset label {label!r}")


def canonical_split(label: str) -> str:
    """Map a split label (`Composition Split`, `index`, `PT Groups Split`, ...) to its name.

    Returns names in `DROPPED_SPLITS` as well; raises `ValueError` for unknown labels.
    """
    key = _key(label)
    key = _SPLIT_ALIASES.get(key, key)
    if key in SPLITS or key in DROPPED_SPLITS:
        return key
    raise ValueError(f"unknown split label {label!r}")


def canonical_set(label: str) -> str:
    """Map a set label (`Train `, `Validation`, ...) to `train`, `val` or `test`."""
    key = label.strip().lower()
    key = _SET_ALIASES.get(key, key)
    if key in SETS:
        return key
    raise ValueError(f"unknown set label {label!r}")


def canonical_metric(label: str) -> str:
    """Map a metric label (`MAE`, `R2`, `R²`, ...) to `mae`, `rmse` or `r2`."""
    key = label.strip().lower()
    key = _METRIC_ALIASES.get(key, key)
    if key in METRICS:
        return key
    raise ValueError(f"unknown metric label {label!r}")
