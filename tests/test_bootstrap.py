import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oodmatbench import bootstrap, metrics, splits, targets
from oodmatbench.catalog import DATASETS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / splits.DEFAULT_OUT
TARGETS_DIR = ROOT / targets.DEFAULT_OUT
LABELS = ROOT / targets.DEFAULT_LABELS
GRID = [(d, s) for d in DATASETS for s in SPLITS]


def _lines(dataset: str, split: str, name: str) -> list[str]:
    return (SPLITS_DIR / dataset / split / name).read_text().splitlines()


def test_ptgroups() -> None:
    assert bootstrap.ptgroups("O Te Hf") == "group4 group16"
    assert bootstrap.ptgroups("La Lu U") == "group3"
    assert bootstrap.ptgroups("H Kr") == "group1 group18"
    assert len(bootstrap.PT_GROUP) == 118


@pytest.mark.skipif(not LABELS.is_dir(), reason="MatFold labels not built (make labels)")
@pytest.mark.parametrize("dataset", DATASETS)
def test_ptgroups_match_matfold(dataset: str) -> None:
    labels = pd.read_csv(targets.target_path(LABELS, dataset), dtype=str, keep_default_na=False)
    theirs = labels["ptgroups"].map(lambda v: set(v.split()))
    mine = labels["elements"].map(lambda v: set(bootstrap.ptgroups(v).split()))
    assert (mine == theirs).all()


@pytest.mark.parametrize(("dataset", "split"), GRID)
def test_test_groups(dataset: str, split: str) -> None:
    groups = bootstrap.test_groups(dataset, split, SPLITS_DIR, TARGETS_DIR)
    test_ids = _lines(dataset, split, "test_ids.txt")
    assert groups.index.tolist() == test_ids
    if split == "random":
        assert groups.tolist() == [(m,) for m in test_ids]
        return
    held_out = _lines(dataset, split, "held_out_groups.txt")
    rank = {g: i for i, g in enumerate(held_out)}
    assert {g for gs in groups for g in gs} == set(held_out)
    for gs in groups:
        assert gs and [rank[g] for g in gs] == sorted(rank[g] for g in gs)
    if split in bootstrap.SINGLE_LABEL:
        assert (groups.map(len) == 1).all()


@pytest.mark.parametrize("dataset", DATASETS)
def test_ptgroups_split_is_clean(dataset: str) -> None:
    # Checks `PT_GROUP` on committed data: the ptgroups splits took MatFold's search branch, so a
    # material is in test exactly when it has a held-out periodic-table group.
    held_out = set(_lines(dataset, "ptgroups", "held_out_groups.txt"))
    table = targets.read_targets(targets.target_path(TARGETS_DIR, dataset)).set_index("mat_id")
    for s in ("train", "val", "test"):
        ids = _lines(dataset, "ptgroups", f"{s}_ids.txt")
        has = table.loc[ids, "elements"].map(
            lambda e: bool(set(bootstrap.ptgroups(e).split()) & held_out)
        )
        assert has.all() if s == "test" else not has.any()


def test_known_groups() -> None:
    perov = bootstrap.test_groups("perovskites", "ptgroups", SPLITS_DIR, TARGETS_DIR)
    assert (perov.map(len) == 2).sum() == 126
    cubic = bootstrap.test_groups("perovskites", "crystalsys", SPLITS_DIR, TARGETS_DIR)
    assert set(cubic) == {("cubic",)}


def test_test_groups_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        bootstrap.test_groups("jdft2d", "ptrows", SPLITS_DIR, TARGETS_DIR)
    folder = tmp_path / "jdft2d" / "crystalsys"
    folder.mkdir(parents=True)
    ids = _lines("jdft2d", "crystalsys", "test_ids.txt")
    (folder / "test_ids.txt").write_text("\n".join(ids) + "\n")
    (folder / "held_out_groups.txt").write_text("cubic\n")
    with pytest.raises(ValueError, match="no held-out label"):
        bootstrap.test_groups("jdft2d", "crystalsys", tmp_path, TARGETS_DIR)
    (folder / "held_out_groups.txt").write_text("tetragonal\ncubic\n")
    with pytest.raises(ValueError, match="without a test material"):
        bootstrap.test_groups("jdft2d", "crystalsys", tmp_path, TARGETS_DIR)


def _rng() -> np.random.Generator:
    return np.random.default_rng(1)


def test_resample_weights_singletons_are_material_bootstrap() -> None:
    w = bootstrap.resample_weights([(str(i),) for i in range(50)], 200, _rng())
    assert w.shape == (200, 50)
    assert (w == np.round(w)).all()
    assert (w.sum(axis=1) == 50).all()


def test_resample_weights_one_group_resamples_materials() -> None:
    w = bootstrap.resample_weights([("a",)] * 30, 200, _rng())
    assert (w.sum(axis=1) == 30).all()
    assert np.min(w.std(axis=0)) > 0  # not degenerate, unlike a group-only bootstrap


def test_resample_weights_group_stage() -> None:
    # Two groups of very different size: the group draw makes resample sizes vary.
    groups = [("big",)] * 90 + [("small",)] * 10
    w = bootstrap.resample_weights(groups, 400, _rng())
    assert set(np.unique(w.sum(axis=1))) == {20.0, 100.0, 180.0}
    big = w[:, :90].sum(axis=1)
    assert set(np.unique(big)) == {0.0, 90.0, 180.0}


def test_resample_weights_unbiased_with_shared_members() -> None:
    groups = [("a",), ("a", "b"), ("b",), ("b",), ("c",)]
    w = bootstrap.resample_weights(groups, 20000, _rng())
    np.testing.assert_allclose(w.mean(axis=0), 1.0, atol=0.03)
    shared = np.unique(w[:, 1])
    assert np.allclose(shared * 2, np.round(shared * 2))  # half a count per membership


@pytest.mark.parametrize(
    ("groups", "n", "match"),
    [
        ([], 10, "at least one material"),
        ([()], 10, "at least one group"),
        ([("a", "a")], 10, "without repeats"),
        ([("a",)], 0, "n_resamples"),
    ],
)
def test_resample_weights_errors(groups: list[tuple[str, ...]], n: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bootstrap.resample_weights(groups, n, _rng())


def test_split_weights_reproducible_and_paired() -> None:
    kw: dict[str, Any] = {"splits_dir": SPLITS_DIR, "targets_dir": TARGETS_DIR, "n_resamples": 50}
    ids, w = bootstrap.split_weights("jdft2d", "elements", **kw)
    ids2, w2 = bootstrap.split_weights("jdft2d", "elements", **kw)
    assert ids == ids2 == _lines("jdft2d", "elements", "test_ids.txt")
    np.testing.assert_array_equal(w, w2)
    _, other = bootstrap.split_weights("jdft2d", "elements", seed=1, **kw)
    assert not np.array_equal(w, other)
    _, random = bootstrap.split_weights("jdft2d", "random", **kw)
    assert random.shape[1] == len(_lines("jdft2d", "random", "test_ids.txt"))


def test_split_weights_keep() -> None:
    kw: dict[str, Any] = {"splits_dir": SPLITS_DIR, "targets_dir": TARGETS_DIR, "n_resamples": 20}
    all_ids = _lines("phonons", "sgnum", "test_ids.txt")
    keep = set(all_ids[::3])
    ids, w = bootstrap.split_weights("phonons", "sgnum", keep=keep, **kw)
    assert ids == [m for m in all_ids if m in keep]
    assert w.shape == (20, len(ids))
    with pytest.raises(ValueError, match="not test materials"):
        bootstrap.split_weights("phonons", "sgnum", keep={"mat999999"}, **kw)


Y = np.array([1.0, 2.0, 3.0, 5.0])
P = np.array([1.5, 2.0, 2.0, 6.0])


def test_weighted_regression_matches_metrics() -> None:
    counts = np.array([[1, 1, 1, 1], [2, 0, 1, 3], [0, 1, 0, 1]], dtype=np.float32)
    out = bootstrap.weighted_regression(Y, P, counts)
    for b, row in enumerate(counts.astype(int)):
        expected = metrics.regression(np.repeat(Y, row), np.repeat(P, row))
        for k, v in expected.items():
            assert out[k][b] == pytest.approx(v)


def test_weighted_regression_constant_resample() -> None:
    out = bootstrap.weighted_regression(Y, P, np.array([[0, 2, 0, 0]]))
    assert math.isnan(out["r2"][0])
    assert out["mae"][0] == 0.0


def test_bootstrap_score_matches_score() -> None:
    y_train = np.array([0.0, 4.0])
    out = bootstrap.bootstrap_score(Y, P, np.ones((2, 4)), y_train=y_train, mad_value=2.0)
    expected = metrics.score(Y, P, y_train=y_train, mad_value=2.0)
    assert set(out) == set(expected)
    for k, v in expected.items():
        np.testing.assert_allclose(out[k], v)


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (np.ones((2, 3)), "shape"),
        (np.ones(4), "shape"),
        (-np.ones((1, 4)), "negative"),
        (np.zeros((1, 4)), "empty resample"),
        (np.full((1, 4), np.nan), "non-finite"),
    ],
)
def test_weights_errors(weights: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        bootstrap.weighted_regression(Y, P, weights)


def test_ci() -> None:
    samples = np.arange(1001, dtype=float)
    assert bootstrap.ci(samples) == pytest.approx((25.0, 975.0))
    assert bootstrap.ci(samples, 0.5) == pytest.approx((250.0, 750.0))
    lo, hi = bootstrap.ci([1.0, math.nan])
    assert math.isnan(lo) and math.isnan(hi)
    with pytest.raises(ValueError, match="level"):
        bootstrap.ci(samples, 1.0)
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap.ci([])


def test_difference_and_degradation() -> None:
    a = np.array([2.0, 3.0, 4.0, 5.0])
    b = np.array([1.0, 3.0, 5.0, 1.0])
    lo, hi, p = bootstrap.difference_ci(a, b, level=0.5)
    assert (lo, hi) == tuple(np.quantile(a - b, [0.25, 0.75]))
    assert p == 0.75
    np.testing.assert_allclose(bootstrap.degradation_samples(a, b), a / b)
    with pytest.raises(ValueError, match="shape"):
        bootstrap.difference_ci(a, b[:2])
    with pytest.raises(ValueError, match="positive"):
        bootstrap.degradation_samples(a, b - 1)
