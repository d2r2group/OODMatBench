import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oodmatbench import metrics, splits, targets
from oodmatbench.catalog import DATASETS

ROOT = Path(__file__).resolve().parents[1]
Y = np.array([1.0, 2.0, 3.0])
P = np.array([1.0, 2.0, 5.0])


def test_regression() -> None:
    m = metrics.regression(Y, P)
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(math.sqrt(4 / 3))
    assert m["r2"] == pytest.approx(1 - 4 / 2)
    perfect = metrics.regression(Y, Y)
    assert perfect == {"mae": 0.0, "rmse": 0.0, "r2": 1.0}


def test_accepts_lists_and_series() -> None:
    assert metrics.mae([1, 2], pd.Series([2.0, 2.0])) == 0.5


@pytest.mark.parametrize(
    ("y_true", "y_pred", "match"),
    [
        ([], [], "non-empty"),
        ([[1.0]], [[1.0]], "1-D"),
        ([1.0, 2.0], [1.0], "differ in length"),
        ([1.0, math.nan], [1.0, 2.0], "y_true: non-finite"),
        ([1.0, 2.0], [1.0, math.inf], "y_pred: non-finite"),
    ],
)
def test_bad_input(y_true: list[object], y_pred: list[object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        metrics.mae(y_true, y_pred)


def test_r2_constant_target() -> None:
    with pytest.raises(ValueError, match="constant"):
        metrics.r2([2.0, 2.0], [1.0, 3.0])


def test_mad() -> None:
    # mean 2.5, deviations 1.5, 0.5, 0.5, 1.5
    assert metrics.mad([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    assert metrics.mad([5.0]) == 0.0


def test_normalized_mae_and_degradation() -> None:
    assert metrics.normalized_mae(0.5, 2.0) == 0.25
    assert metrics.degradation_ratio(0.3, 0.2) == pytest.approx(1.5)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="positive"):
            metrics.normalized_mae(0.5, bad)
        with pytest.raises(ValueError, match="positive"):
            metrics.degradation_ratio(0.5, bad)


def test_mean_predictor_has_normalized_mae_one() -> None:
    y = np.array([0.3, 1.7, 2.0, 5.5, -1.0])
    assert metrics.normalized_mae(
        metrics.mae(y, np.full_like(y, y.mean())), metrics.mad(y)
    ) == pytest.approx(1.0)


def test_dummy_mae() -> None:
    # train mean 2.0; test targets 1, 4 → |1-2| + |4-2| = 3, mean 1.5
    assert metrics.dummy_mae([1.0, 3.0], [1.0, 4.0]) == 1.5


def test_score() -> None:
    s = metrics.score(Y, P, y_train=[0.0, 4.0], mad_value=2.0)
    assert set(s) == {"mae", "rmse", "r2", "nmae", "dummy_mae"}
    assert s["nmae"] == pytest.approx(1 / 3)
    assert s["dummy_mae"] == pytest.approx(2 / 3)  # |1-2| + 0 + |3-2|, train mean 2


def _write_targets(root: Path, dataset: str, y: list[float]) -> None:
    table = pd.DataFrame(
        {c: [""] * len(y) for c in targets.COLUMNS}
        | {"mat_id": [f"mat{i}" for i in range(len(y))], "y_true": y}
    )
    root.mkdir(parents=True, exist_ok=True)
    targets.target_path(root, dataset).write_bytes(targets.to_bytes(table))


def test_write_and_read_dataset_mad(tmp_path: Path) -> None:
    _write_targets(tmp_path / "t", "jdft2d", [1.0, 2.0, 3.0, 4.0])
    _write_targets(tmp_path / "t", "phonons", [0.1, 0.2])
    data = metrics.mad_table_bytes(tmp_path / "t", ["jdft2d", "phonons"])
    rows = data.decode().splitlines()
    assert rows == ["dataset,unit,n,mad", "jdft2d,meV/atom,4,1.0", "phonons,cm^-1,2,0.05"]
    assert metrics.dataset_mad(tmp_path / "t", "jdft2d") == (4, 1.0)


def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for d in DATASETS:
        _write_targets(tmp_path / "t", d, [0.0, 2.0])
    out = tmp_path / "r" / "dataset_mad.csv"
    metrics.main(["--targets", str(tmp_path / "t"), "--out", str(out)])
    assert metrics.read_dataset_mad(out) == dict.fromkeys(DATASETS, 1.0)
    mtime = out.stat().st_mtime_ns
    metrics.main(["--targets", str(tmp_path / "t"), "--out", str(out)])
    assert out.stat().st_mtime_ns == mtime  # unchanged content is not rewritten


def test_committed_dataset_mad_is_current() -> None:
    path = ROOT / metrics.DEFAULT_OUT
    assert path.read_bytes() == metrics.mad_table_bytes(ROOT / targets.DEFAULT_OUT)


MATBENCH = ROOT / targets.DEFAULT_MATBENCH


@pytest.mark.skipif(not MATBENCH.is_dir(), reason="Matbench data not downloaded (make matbench)")
@pytest.mark.parametrize("dataset", DATASETS)
def test_committed_dataset_mad_matches_matbench(dataset: str) -> None:
    # Canonical dataset = Matbench minus the empty-graph IDs dropped from every validated split.
    got = metrics.read_dataset_mad(ROOT / metrics.DEFAULT_OUT)[dataset]
    path = MATBENCH / f"{DATASETS[dataset].matbench_name}.json.gz"
    drop = {splits.mat_number(m) for m in splits.EMPTY_GRAPH.get(dataset, ())}
    y = [y for n, y, _ in targets.matbench_rows(path) if n not in drop]
    assert got == pytest.approx(metrics.mad(y), rel=1e-12)
