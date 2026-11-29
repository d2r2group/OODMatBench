from pathlib import Path

import pandas as pd
import pytest

from oodmatbench import predictions


def _df(**cols: list[object]) -> pd.DataFrame:
    base: dict[str, list[object]] = {
        "mat_id": ["mat10", "mat2", "mat3"],
        "set": ["test", "test", "val"],
        "y_pred": [1.0, 2.5, -0.125],
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_prediction_path() -> None:
    path = predictions.prediction_path(Path("models"), "CGCNN", "jdft2d", "random")
    assert path == Path("models/CGCNN/predictions/jdft2d/random.csv.gz")


def test_write_read_round_trip_sorted(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b.csv.gz"
    predictions.write(_df(y_pred=[1.0, 0.1 + 0.2, 1.4987943]), path)
    df = predictions.read(path)
    # val before test, then by mat number (mat2 < mat10)
    assert df["mat_id"].tolist() == ["mat3", "mat2", "mat10"]
    assert df["set"].tolist() == ["val", "test", "test"]
    # floats survive exactly (shortest round-trip repr)
    assert df["y_pred"].tolist() == [1.4987943, 0.1 + 0.2, 1.0]


def test_write_is_byte_reproducible(tmp_path: Path) -> None:
    a, b = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    predictions.write(_df(), a)
    predictions.write(_df().iloc[::-1], b)
    assert a.read_bytes() == b.read_bytes()


def test_y_std_column_kept(tmp_path: Path) -> None:
    path = tmp_path / "p.csv.gz"
    predictions.write(_df(y_std=[0.5, 0.0, 2.0]), path)
    assert list(predictions.read(path).columns) == ["mat_id", "set", "y_pred", "y_std"]


@pytest.mark.parametrize(
    ("df", "match"),
    [
        (_df().drop(columns="y_pred"), "missing"),
        (_df(y_true=[1, 2, 3]), "unexpected"),
        (_df(set=["test", "test", "validation"]), "unknown sets"),
        (_df(mat_id=["mat1", "mat1", "mat3"]), "more than one row"),
        (_df(mat_id=["mat1", "x", "mat3"]), "not a mat_id"),
        (_df(mat_id=["mat1", "['mat2']", "mat3"]), "not a mat_id"),
        (_df(mat_id=["mat1", "mb-jdft2d-2", "mat3"]), "not a mat_id"),
        (_df(y_pred=[1.0, float("nan"), 0.0]), "non-finite y_pred"),
        (_df(y_pred=[1.0, float("inf"), 0.0]), "non-finite y_pred"),
        (_df(y_pred=["1.0", "abc", "0"]), "y_pred is not a number: 'abc'"),
        (_df(y_pred=["1.0", "", "0"]), "y_pred is not a number: ''"),
        (_df(y_std=[1.0, "n/a", 0.0]), "y_std is not a number: 'n/a'"),
        (_df(y_std=["1.0", "-1", "0"]), "negative y_std"),
        (_df(y_std=[1.0, -1.0, 0.0]), "negative y_std"),
    ],
)
def test_validate_rejects(df: pd.DataFrame, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        predictions.validate(df)


def test_fill_missing_limits() -> None:
    ids = [f"mat{i}" for i in range(10_000)]

    def pred(n_missing: int) -> pd.Series:
        return pd.Series(1.0, index=ids[n_missing:])

    out = predictions.fill_missing(pred(2), ids, 0.5, where="w")
    assert out.index.tolist() == ids and out.iloc[:2].tolist() == [0.5, 0.5]
    assert (out.iloc[2:] == 1.0).all()
    n = predictions.MAX_FALLBACK_N
    predictions.fill_missing(pred(n), ids, 0.5, where="w")
    with pytest.raises(ValueError, match=f"w: {n + 1} of 10000 IDs"):
        predictions.fill_missing(pred(n + 1), ids, 0.5, where="w")
    # without the count limit (train sets) only the share applies
    share = int(predictions.MAX_FALLBACK * len(ids))
    predictions.fill_missing(pred(share), ids, 0.5, where="w", max_n=None)
    with pytest.raises(ValueError, match="train-mean fallback covers at most 5%"):
        predictions.fill_missing(pred(share + 1), ids, 0.5, where="w", max_n=None)


def test_read_rejects_empty_and_text_cells(tmp_path: Path) -> None:
    path = tmp_path / "p.csv"
    for cell, match in (("", "y_pred is not a number: ''"), ("nan", "not a number: 'nan'")):
        path.write_text(f"mat_id,set,y_pred\nmat1,val,1.5\nmat2,test,{cell}\n")
        with pytest.raises(ValueError, match=match):
            predictions.read(path)
