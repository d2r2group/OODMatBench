"""Group bootstrap of test-set metrics: 95 % test-sampling CIs and paired comparisons.

A split's test set is the union of its held-out groups (`data/splits/<dataset>/<split>/
held_out_groups.txt`), so its materials are not independent draws: they come in groups. Each test
material belongs to the held-out groups it has a label of (`test_groups`):

- `random`: every material is its own group (plain material bootstrap);
- `composition`, `chemsys`, `sgnum`, `pointgroup`, `crystalsys`: one group, the material's MatFold
  label (from `data/targets/`; chemsys = its elements joined by `-`);
- `elements`, `ptgroups`: every held-out label the material has (e.g. perovskites `ptgroups`:
  126 materials contain both a group-6 and a group-8 element), in `held_out_groups.txt` order.
  Periodic-table groups follow MatFold (pymatgen `Element.group`: lanthanides and actinides are
  group 3; `PT_GROUP`).

Resampling is two-stage (`resample_weights`): draw G groups with replacement out of the split's G
held-out groups, then, for each drawn group, its members with replacement. A material in k groups
counts 1/k per membership, so every material has expected weight 1, as in the point estimate.
Both stages matter: many splits hold out only 1-3 groups (crystalsys, perovskites sgnum, the mp_*
ptgroups), where resampling groups alone would give a zero-width CI. A resample is a vector of
per-material weights, and every metric is the weighted version of `oodmatbench.metrics`
(`bootstrap_score`).

The CIs cover test sampling only (which held-out groups, and which of their materials, were
tested), not the choice of held-out groups or the training seed.

Pairing: the resamples of a (dataset, split) depend only on its test materials and a seed derived
from `SEED` and the dataset and split names (`split_rng`), so every model scored on the same test
materials gets the same resamples, and model-vs-model differences are taken per resample
(`difference_ci`). Split-vs-random comparisons of one model (`degradation_samples`, normalized-MAE
differences) combine the two splits' resamples, which are independent, resample by resample.
CIs are percentile intervals (`ci`).
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from oodmatbench import metrics, targets
from oodmatbench.catalog import SPLITS
from oodmatbench.splits import DEFAULT_OUT as DEFAULT_SPLITS

SEED = 0
N_RESAMPLES = 1000
LEVEL = 0.95
_CHUNK = 64  # resamples per block in the R² sum (bounds temporaries)

SINGLE_LABEL = frozenset({"composition", "chemsys", "sgnum", "pointgroup", "crystalsys"})
MULTI_LABEL = frozenset({"elements", "ptgroups"})

_PT_COLUMNS: dict[int, str] = {
    1: "H Li Na K Rb Cs Fr",
    2: "Be Mg Ca Sr Ba Ra",
    3: "Sc Y La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr",
    4: "Ti Zr Hf Rf",
    5: "V Nb Ta Db",
    6: "Cr Mo W Sg",
    7: "Mn Tc Re Bh",
    8: "Fe Ru Os Hs",
    9: "Co Rh Ir Mt",
    10: "Ni Pd Pt Ds",
    11: "Cu Ag Au Rg",
    12: "Zn Cd Hg Cn",
    13: "B Al Ga In Tl Nh",
    14: "C Si Ge Sn Pb Fl",
    15: "N P As Sb Bi Mc",
    16: "O S Se Te Po Lv",
    17: "F Cl Br I At Ts",
    18: "He Ne Ar Kr Xe Rn Og",
}
# Element -> periodic-table group as MatFold labels it (pymatgen `Element.group`).
PT_GROUP: dict[str, int] = {e: g for g, row in _PT_COLUMNS.items() for e in row.split()}


def ptgroups(elements: str) -> str:
    """MatFold `ptgroups` labels of space-separated elements (`O Te Hf` -> `group4 group16`)."""
    return " ".join(f"group{g}" for g in sorted({PT_GROUP[e] for e in elements.split()}))


def _read_lines(path: Path) -> list[str]:
    return path.read_text().splitlines()


def material_labels(table: pd.DataFrame, split: str) -> list[set[str]]:
    """MatFold labels of each row of a target table under a non-random split (module docstring):
    one label for `SINGLE_LABEL` splits, every element or periodic-table group for `MULTI_LABEL`.
    """
    elements = table["elements"]
    if split == "chemsys":
        return [{e} for e in elements.str.replace(" ", "-")]
    if split in SINGLE_LABEL:
        return [{v} for v in table[split]]
    if split in MULTI_LABEL:
        own = elements if split == "elements" else elements.map(ptgroups)
        return [set(v.split()) for v in own]
    raise ValueError(f"no MatFold labels for split {split!r}")


def test_groups(
    dataset: str,
    split: str,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
) -> pd.Series:
    """Held-out groups of every canonical test material of (dataset, split), as tuples, indexed
    by `mat_id` in `test_ids.txt` order (see the module docstring).

    `ValueError` if a test material has no held-out label or a held-out group no test material.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    folder = splits_dir / dataset / split
    test_ids = _read_lines(folder / "test_ids.txt")
    index = pd.Index(test_ids, name="mat_id")
    if split == "random":
        return pd.Series([(m,) for m in test_ids], index=index, name="groups", dtype=object)
    held_out = _read_lines(folder / "held_out_groups.txt")
    table = targets.read_targets(targets.target_path(targets_dir, dataset)).set_index("mat_id")
    labels = material_labels(table.loc[test_ids], split)
    where = f"{dataset}/{split}"
    # positions of each held-out group, so a material's groups come in held_out order
    position: dict[str, list[int]] = {}
    for i, g in enumerate(held_out):
        position.setdefault(g, []).append(i)
    groups = []
    for mat_id, mine in zip(test_ids, labels, strict=True):
        found = tuple(held_out[i] for i in sorted(i for g in mine for i in position.get(g, ())))
        if not found:
            raise ValueError(f"{where}: test material {mat_id} has no held-out label")
        groups.append(found)
    empty = set(held_out) - {g for found in groups for g in found}
    if empty:
        raise ValueError(f"{where}: held-out groups without a test material: {sorted(empty)[:5]}")
    return pd.Series(groups, index=index, name="groups", dtype=object)


def split_rng(dataset: str, split: str, seed: int = SEED) -> np.random.Generator:
    """Random generator of one (dataset, split): fixed by `seed` and the two names."""
    entropy = [seed, zlib.crc32(dataset.encode()), zlib.crc32(split.encode())]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def resample_weights(
    groups: Sequence[Sequence[str]] | pd.Series, n_resamples: int, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Two-stage bootstrap weights, shape `(n_resamples, len(groups))` (module docstring).

    `groups[i]` lists the groups of material i (at least one, no repeats). A group drawn c times
    contributes c independent resamples of its members; a material in k groups counts 1/k per draw.
    Without multi-group materials the weights are whole numbers (resample counts).
    """
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    member_of = [tuple(g) for g in groups]
    if not member_of:
        raise ValueError("groups: expected at least one material")
    if any(not g or len(set(g)) != len(g) for g in member_of):
        raise ValueError("groups: every material needs at least one group, without repeats")
    n = len(member_of)
    # One row per (material, group) membership, sorted by group.
    material = np.repeat(np.arange(n), [len(g) for g in member_of])
    _, group = np.unique(
        np.array([x for g in member_of for x in g], dtype=str), return_inverse=True
    )
    share = 1.0 / np.array([len(member_of[i]) for i in material])
    order = np.argsort(group, kind="stable")
    material, share = material[order], share[order]
    size = np.bincount(group)
    start = np.concatenate(([0], np.cumsum(size)[:-1]))
    n_groups = size.size
    out = np.empty((n_resamples, n), dtype=np.float32)
    for b in range(n_resamples):
        drawn = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        which = np.repeat(np.arange(n_groups), drawn * size)
        row = start[which] + rng.integers(0, size[which])
        counts = np.bincount(row, minlength=material.size)
        out[b] = np.bincount(material, weights=counts * share, minlength=n)
    return out


def split_weights(
    dataset: str,
    split: str,
    *,
    keep: Collection[str] | None = None,
    splits_dir: Path = DEFAULT_SPLITS,
    targets_dir: Path = targets.DEFAULT_OUT,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> tuple[list[str], npt.NDArray[np.float32]]:
    """`(mat_ids, weights)`: the test materials of (dataset, split) and their resample weights.

    `keep` (optional) restricts the test set to those materials before resampling, so groups and
    pairing refer to the materials actually scored; groups left without a material drop out.
    `mat_ids` keeps `test_ids.txt` order; callers align predictions to it.
    """
    groups = test_groups(dataset, split, splits_dir, targets_dir)
    if keep is not None:
        unknown = set(keep) - set(groups.index)
        if unknown:
            raise ValueError(f"{dataset}/{split}: not test materials: {sorted(unknown)[:5]}")
        groups = groups[groups.index.isin(set(keep))]
    weights = resample_weights(groups, n_resamples, split_rng(dataset, split, seed))
    return groups.index.tolist(), weights


def _weights(weights: npt.ArrayLike, n: int) -> np.ndarray:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] != n:
        raise ValueError(f"weights: expected shape (n_resamples, {n}), got {w.shape}")
    if not np.isfinite(w).all() or (w < 0).any() or (w.sum(axis=1) <= 0).any():
        raise ValueError("weights: non-finite or negative entries, or an empty resample")
    return w


def _scores(
    t: np.ndarray, p: np.ndarray, w: np.ndarray, extra: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Weighted MAE, RMSE, R² per row of `w`, plus the weighted mean of every `extra` column."""
    err = p - t
    columns = np.column_stack([np.abs(err), err**2, t, *extra.values()])
    total = w.sum(axis=1)
    means = (w @ columns) / total[:, None]
    ss_res = means[:, 1] * total
    ss_tot = np.empty(len(w))
    for i in range(0, len(w), _CHUNK):
        dev = t[None, :] - means[i : i + _CHUNK, 2, None]
        ss_tot[i : i + _CHUNK] = np.einsum("bi,bi->b", w[i : i + _CHUNK], dev**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)
    out = {"mae": means[:, 0], "rmse": np.sqrt(means[:, 1]), "r2": r2}
    return out | {k: means[:, 3 + j] for j, k in enumerate(extra)}


def weighted_regression(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike, weights: npt.ArrayLike
) -> dict[str, np.ndarray]:
    """MAE, RMSE, R² of every resample (one value per row of `weights`).

    R² is NaN in a resample whose targets are all equal.
    """
    t, p = metrics._pair(y_true, y_pred)
    return _scores(t, p, _weights(weights, t.size), {})


def bootstrap_score(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    y_train: npt.ArrayLike,
    mad_value: float,
) -> dict[str, np.ndarray]:
    """Resampled `metrics.score`: MAE, RMSE, R², normalized MAE, dummy MAE per resample.

    Only the test set is resampled; the dummy's train mean and the dataset MAD stay fixed.
    """
    t, p = metrics._pair(y_true, y_pred)
    mad_value = metrics._positive(mad_value, "mad")
    dummy_err = np.abs(t - metrics._vector(y_train, "y_train").mean())
    out = _scores(t, p, _weights(weights, t.size), {"dummy_mae": dummy_err})
    out["nmae"] = out["mae"] / mad_value
    return out


def ci(samples: npt.ArrayLike, level: float = LEVEL) -> tuple[float, float]:
    """Percentile interval of bootstrap `samples`; `(nan, nan)` if any sample is NaN."""
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("samples: expected a non-empty 1-D array")
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if np.isnan(arr).any():
        return math.nan, math.nan
    alpha = (1 - level) / 2
    lo, hi = np.quantile(arr, [alpha, 1 - alpha])
    return float(lo), float(hi)


def difference_ci(
    a: npt.ArrayLike, b: npt.ArrayLike, level: float = LEVEL
) -> tuple[float, float, float]:
    """`(lo, hi, p)`: CI of the per-resample difference a - b and p = fraction of resamples with
    a >= b. `a`, `b`: the same resamples (models on one split) or independent ones of equal count
    (one model on a split and on random)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"a and b differ in shape: {x.shape} vs {y.shape}")
    lo, hi = ci(x - y, level)
    return lo, hi, float(np.mean(x >= y))


def degradation_samples(mae_ood: npt.ArrayLike, mae_random: npt.ArrayLike) -> np.ndarray:
    """Per-resample degradation ratio OOD MAE / random MAE (independent resamples, equal count)."""
    x, y = np.asarray(mae_ood, dtype=float), np.asarray(mae_random, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"mae_ood and mae_random differ in shape: {x.shape} vs {y.shape}")
    if not (y > 0).all():
        raise ValueError("mae_random must be positive")
    return np.asarray(x / y)
