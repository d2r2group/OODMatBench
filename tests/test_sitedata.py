"""Tests of the site data export (`oodmatbench.sitedata`) on the versioned `results/`: the files
carry the leaderboard's and `oodmatbench.views`' numbers unchanged."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oodmatbench import metadata, palette, periodic, permaterial, sitedata, targets, views
from oodmatbench.catalog import SPLITS
from oodmatbench.permaterial import hex_bins
from oodmatbench.scoring import DEFAULT_OUT

ROOT = Path(__file__).resolve().parents[1]
RESULTS = views.Results(ROOT / DEFAULT_OUT)


@pytest.fixture(scope="module")
def export(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site")
    sitedata.write_site_data(RESULTS, out / "data", out / "static", ROOT / sitedata.DEFAULT_LOGO)
    return out


def load(export: Path, name: str) -> Any:
    return json.loads((export / "data" / name).read_text())


def close(a: float | None, b: float | None) -> bool:
    """Equal, or both missing (JSON null vs NaN)."""
    if a is None or b is None or (isinstance(b, float) and math.isnan(b)):
        return a is None and (b is None or math.isnan(b))
    return a == pytest.approx(b, rel=1e-12)


def test_leaderboard_copied_as_is(export: Path) -> None:
    assert (export / "data" / "leaderboard.json").read_bytes() == (
        RESULTS.root / "leaderboard.json"
    ).read_bytes()


def test_meta(export: Path) -> None:
    lb = RESULTS.leaderboard
    meta = load(export, "meta.json")
    assert meta["order"] == {
        "models": views.models(lb),
        "datasets": views.datasets(lb),
        "splits": views.split_order(lb),
    }
    assert meta["colors"]["models"] == palette.MODEL_COLORS
    assert meta["colors"]["splits"] == palette.SPLIT_COLORS
    assert meta["markers"] == palette.DATASET_MARKERS
    assert meta["ratio_ticks"] == list(palette.RATIO_TICKS)
    assert [s["name"] for s in meta["splits"]] == views.split_order(lb)
    difficulty = views.split_difficulty(lb)
    for s in meta["splits"]:
        assert s["group"] in sitedata.SPLIT_GROUPS
        assert s["difficulty"] == (difficulty[s["name"]] if s["name"] != "random" else None)
    assert meta["duplicates"] == [
        {**d, "note": "† perovskites pointgroup: same test set as sgnum"} for d in lb["duplicates"]
    ]
    assert meta["periodic"]["positions"]["Fe"] == list(periodic.POSITIONS["Fe"])
    assert meta["leaderboard_schema_version"] == lb["schema_version"]
    assert meta["benchmark_version"] == lb["benchmark_version"]
    cells = views.split_cells(lb)
    assert all(s["datasets"] == cells[s["name"]] for s in meta["splits"])
    assert [g["name"] for g in meta["split_groups"]] == list(sitedata.SPLIT_GROUPS)
    assert all(g["note"] for g in meta["split_groups"])


def test_meta_caveats(export: Path) -> None:
    lb = RESULTS.leaderboard
    meta = load(export, "meta.json")
    ex = pd.read_csv(ROOT / "data" / "splits" / "excluded_ids.csv")
    assert sum(e["all"] for e in meta["excluded"].values()) == int((ex["splits"] == "all").sum())
    assert meta["excluded"]["mp_e_form"] == {"all": 31, "split": 3, "splits": ["elements"]}
    assert meta["few_groups_max"] == views.FEW_GROUPS
    assert meta["few_groups"] == views.few_group_cells(RESULTS)
    caveats = load(export, "caveats.json")
    retrain = views.retrain_gap(lb)
    assert caveats["retrain"] == json.loads(json.dumps(retrain))
    ratios = sorted(r["ratio"] for r in retrain)
    assert caveats["retrain_median"] == ratios[len(ratios) // 2]  # 7 models: the middle one
    assert round(caveats["retrain_halfwidth_median"], 2) == 0.03  # CR8: CIs about ±3 %
    assert caveats["nested"] == views.nested_test_sets(lb)
    assert caveats["headline"] == json.loads(json.dumps(views.headline_sensitivity(lb)))


def test_split_info_covers_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(sitedata.SPLIT_INFO) == set(SPLITS)
    info = {k: v for k, v in sitedata.SPLIT_INFO.items() if k != "elements"}
    monkeypatch.setattr(sitedata, "SPLIT_INFO", info)
    with pytest.raises(ValueError, match=r"no SPLIT_INFO for \['elements'\]"):
        sitedata.meta(RESULTS)


def test_ranks_match_leaderboard(export: Path) -> None:
    lb = RESULTS.leaderboard
    ranks = {(r["model"], r["group"]): r for r in load(export, "ranks.json")["ranks"]}
    for r in lb["by_split"]:
        row = ranks[r["model"], r["split"]]
        assert (row["rank"], [row["lo"], row["hi"]], row["p_rank"]) == (
            r["rank"],
            r["rank_ci"],
            r["p_rank"],
        )
    for m in lb["models"]:
        assert ranks[m["name"], views.ALL_OOD]["rank"] == m["rank"]
    tau = {r["group"]: r for r in load(export, "ranks.json")["tau"]}
    ref = views.tau_table(RESULTS)
    assert set(tau) == set(ref.index)
    for g, r in ref.iterrows():
        assert close(tau[str(g)]["estimate"], r["estimate"])


def test_tables_match_views(export: Path) -> None:
    lb = RESULTS.leaderboard
    checks = {
        "input.json": views.input_table(RESULTS),
        "overfit.json": views.overfit_runs(RESULTS),
        "matbench.json": views.matbench_table(RESULTS),
    }
    for name, ref in checks.items():
        got = load(export, name)
        assert len(got) == len(ref), name
        for g, r in zip(got, ref.to_dict("records"), strict=True):
            assert set(g) == set(map(str, r)), name
            for k, v in r.items():
                assert close(g[str(k)], v) if isinstance(v, float) else g[str(k)] == v, (name, k)
    vt = load(export, "val_test.json")
    runs = views.val_test_runs(lb)
    assert [r["test"] for r in vt["runs"]] == list(runs["test"])
    agreement = views.rank_agreement(runs)
    assert [r["tau"] for r in vt["agreement"]] == pytest.approx(list(agreement["tau"]))


def test_diagnostics(export: Path) -> None:
    diag = load(export, "diagnostics.json")
    ref = views.diagnostics_table(RESULTS)
    assert [c["value"] for c in diag["cells"]] == list(ref["value"])
    assert [c[views.DISTANCE] for c in diag["cells"]] == list(ref[views.DISTANCE])
    for col in views.DIAGNOSTICS:
        assert diag["spearman"][col] == pytest.approx(views.spearman(ref[col], ref["value"]))
    assert len(diag["split_stats"]) == len(RESULTS.csv("split_stats"))


def test_model_cards(export: Path) -> None:
    cards = load(export, "models.json")
    assert [c["name"] for c in cards] == views.models(RESULTS.leaderboard)
    models_dir = ROOT / "models"
    for c in cards:
        meta = metadata.load(models_dir, c["name"])
        assert {k: c[k] for k in sitedata.MODEL_CARD_KEYS} == {
            k: meta[k] for k in sitedata.MODEL_CARD_KEYS
        }
        runs = pd.read_csv(models_dir / c["name"] / "runs.csv")
        assert c["n_runs"] == len(runs)
        assert c["n_runs_timed"] == runs["train_time_s"].notna().sum()
        if c["n_runs_timed"]:
            assert c["train_time_s"] == pytest.approx(runs["train_time_s"].sum())
        else:
            assert c["train_time_s"] is None
        assert c["missing"] == meta["predictions"]["missing"]
    assert "predictions" not in cards[0]
    # CrabNet skips single-element materials; the others predict every test ID
    fb = {c["name"]: c["fallback"] for c in cards}
    assert fb["CrabNet"] == {
        "n": 1956,
        "max": 252,
        "cells": 41,
        "n_cells": 56,
        "coverage_min": pytest.approx(0.9797843665768194),
    }
    assert all(f["n"] == 0 and f["coverage_min"] == 1 for m, f in fb.items() if m != "CrabNet")


def test_held_out(export: Path) -> None:
    held = load(export, "held_out.json")
    ref = views.held_out_groups(RESULTS)
    assert len(held) == len(ref)
    for h, r in zip(held, ref.to_dict("records"), strict=True):
        assert h["n_groups"] == r["n_groups"]
        assert len(h["groups"]) == min(r["n_groups"], sitedata.HELD_OUT_LISTED)
        assert [tuple(g) for g in h["groups"]] == r["groups"][: sitedata.HELD_OUT_LISTED]


def test_parity_bins(export: Path) -> None:
    best = views.best_model(RESULTS.leaderboard)
    panels = load(export, f"parity/{best}.json")
    for by_split in panels.values():
        for p in by_split.values():
            assert sum(c for _, _, c in p["bins"]) + p["n_outside"] == p["n_test"]
            assert p["pad"] == permaterial.PAD
    # the extent is the target range widened by `pad` of it on each side, so the site can
    # recover the smallest target from (lo, hi, pad)
    for d, by_split in panels.items():
        y = targets.read_targets(targets.target_path(ROOT / targets.DEFAULT_OUT, d))["y_true"]
        rng = float(y.max() - y.min())
        for p in by_split.values():
            assert p["lo"] == pytest.approx(y.min() - p["pad"] * rng, rel=1e-12, abs=1e-12)
            assert p["hi"] == pytest.approx(y.max() + p["pad"] * rng, rel=1e-12)
            span = p["hi"] - p["lo"]
            y_min = p["lo"] + span * p["pad"] / (1 + 2 * p["pad"])
            assert y_min == pytest.approx(y.min(), abs=1e-9)
    p = panels["log_kvrh"]["random"]
    ref = views.parity_bins(RESULTS, "log_kvrh", "random", best)
    xs = [p["lo"] + col * p["sx"] / 2 for col, _, _ in p["bins"]]
    ys = [p["lo"] + row * p["sy"] / 2 for _, row, _ in p["bins"]]
    assert xs == pytest.approx(list(ref["x"])) and ys == pytest.approx(list(ref["y"]))
    assert [c for _, _, c in p["bins"]] == list(ref["count"])


def test_parity_points(export: Path) -> None:
    """The raw points rebin to the exported hexbins and hold the targets as float32."""
    pdir = export / "static" / sitedata.POINTS_DIR
    index = json.loads((pdir / "index.json").read_text())
    assert list(index) == views.datasets(RESULTS.leaderboard)
    model = views.best_model(RESULTS.leaderboard)
    panels = load(export, f"parity/{model}.json")
    for d, splits in index.items():
        t = np.frombuffer((pdir / d / "true.f32").read_bytes(), dtype="<f4")
        p = np.frombuffer((pdir / d / f"{model}.f32").read_bytes(), dtype="<f4")
        assert list(splits) == list(SPLITS)
        assert sum(n for _, n in splits.values()) == len(t) == len(p)
        for s, (o, n) in splits.items():
            panel = panels[d][s]
            assert n == panel["n_test"]
            tt, pp = t[o : o + n].astype(float), p[o : o + n].astype(float)
            inside = (pp >= panel["lo"]) & (pp <= panel["hi"])
            col, row, count = hex_bins(tt[inside], pp[inside], panel["lo"], panel["hi"])
            assert np.column_stack([col, row, count]).tolist() == panel["bins"]
    y = targets.read_targets(targets.target_path(ROOT / targets.DEFAULT_OUT, "jdft2d"))
    ids = (ROOT / "data/splits/jdft2d/random/test_ids.txt").read_text().splitlines()
    t = np.frombuffer((pdir / "jdft2d" / "true.f32").read_bytes(), dtype="<f4")
    o, n = index["jdft2d"]["random"]
    expected = y.set_index("mat_id").loc[ids, "y_true"].to_numpy().astype("<f4")
    assert t[o : o + n].tolist() == expected.tolist()
    n_models = len(views.models(RESULTS.leaderboard))
    assert len(list(pdir.glob("*/*.f32"))) == len(index) * (1 + n_models)


def test_element_maps(export: Path) -> None:
    mean = load(export, "elements/mean.json")
    table = views.element_table(RESULTS, "mp_e_form")
    assert mean["mp_e_form"]["random"] == pytest.approx(views.random_map(table).to_dict())
    assert mean["mp_e_form"]["delta"]["elements"] == pytest.approx(
        views.delta_map(table, "elements").to_dict()
    )
    held = mean["mp_e_form"]["held_out"]
    assert set(held) <= {"elements", "ptgroups"}
    assert set(held["elements"]) == views.held_out_elements(RESULTS, "mp_e_form", "elements")
    one = load(export, "elements/coGN.json")["mp_e_form"]["random"]
    own = views.random_map(table[table["model"] == "coGN"])
    assert one == pytest.approx(own.to_dict())
    assert "held_out" not in load(export, "elements/coGN.json")["mp_e_form"]


def test_reproducible_and_stale_files_removed(export: Path, tmp_path: Path) -> None:
    out = tmp_path / "data"
    stale = out / "parity" / "Gone.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    stale_points = tmp_path / "static" / sitedata.POINTS_DIR / "jdft2d" / "Gone.f32"
    stale_points.parent.mkdir(parents=True)
    stale_points.write_bytes(b"")
    paths = sitedata.write_site_data(RESULTS, out, tmp_path / "static", ROOT / "assets/logo")
    assert not stale.exists() and not stale_points.exists()
    for p in paths:
        if p.is_relative_to(out):
            assert p.read_bytes() == (export / "data" / p.relative_to(out)).read_bytes()
        elif p.is_relative_to(tmp_path / "static"):
            rel = p.relative_to(tmp_path / "static")
            assert p.read_bytes() == (export / "static" / rel).read_bytes()
    logo = tmp_path / "static" / "logo"
    assert sorted(f.name for f in logo.iterdir()) == sorted(sitedata.LOGO_FILES)
    for f in sitedata.DOWNLOAD_FILES:
        copied = tmp_path / "static" / sitedata.DOWNLOADS_DIR / f
        assert copied.read_bytes() == (RESULTS.root / f).read_bytes()


def test_value_and_dumps() -> None:
    assert sitedata._value(float("nan")) is None
    assert sitedata._value(("a", 1)) == ["a", 1]
    with pytest.raises(ValueError):
        sitedata.dumps({"x": float("nan")})


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sitedata.main(
        [
            *("--results", str(RESULTS.root), "--out", str(tmp_path / "d")),
            *("--static", str(tmp_path / "s"), "--logo", str(ROOT / "assets/logo")),
        ]
    )
    assert (tmp_path / "d" / "meta.json").is_file()
    assert "files in" in capsys.readouterr().out


def test_export_with_a_model_missing() -> None:
    """A results/ without one model (before ALIGNN, or a dropped model) still exports, without
    that model's files or rows."""
    lb = json.loads((RESULTS.root / "leaderboard.json").read_text())
    drop = "MEGNet"
    for key in ("models", "by_split", "by_dataset", "results"):
        lb[key] = [r for r in lb[key] if r.get("name", r.get("model")) != drop]
    docs = sitedata.documents(views.Results(RESULTS.root, _leaderboard=lb))
    assert f"parity/{drop}.json" not in docs and f"elements/{drop}.json" not in docs
    assert drop not in docs["meta.json"]["order"]["models"]
    assert drop not in {r["model"] for r in docs["ranks.json"]["ranks"]}
    assert drop not in {r["model"] for r in docs["overfit.json"]}
    assert drop not in {c["name"] for c in docs["models.json"]}
