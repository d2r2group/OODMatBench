"""Display conventions shared by the paper's figures and the site export
(`oodmatbench.sitedata`): fixed model, split and input colors, dataset markers, the ratio-axis
ticks and the duplicate-split marking. This is the one copy of them.

Colors are fixed per name, never per position, so a model or split keeps its color everywhere and
when models are added (ALIGNN) or splits reordered. Both palettes are colorblind-safe: models use
Paul Tol's "muted" scheme, composition-only models in the reds and structure models in the
greens/blues/purples; splits use Okabe-Ito, with `random` (the ID reference) in dark grey.
Submitted models outside the catalog take `FALLBACK_MODEL_COLORS` in display order
(`model_colors`); all model colors are at least `MIN_DELTA_E` apart (CIE76, tested).
"""

from __future__ import annotations

from collections.abc import Sequence

MODEL_COLORS: dict[str, str] = {
    "CrabNet": "#CC6677",  # rose
    "AMMExpress": "#882255",  # wine
    "MEGNet": "#999933",  # olive
    "SchNet": "#117733",  # green
    "CGCNN": "#44AA99",  # teal
    "coGN": "#88CCEE",  # cyan
    "coNGN": "#332288",  # indigo
    "ALIGNN": "#AA4499",  # purple
}

# Models outside the catalog, in display order (cycled if there are more): Paul Tol's "vibrant"
# orange, blue, magenta and grey, and a brown, the colors at least `MIN_DELTA_E` from every other.
FALLBACK_MODEL_COLORS: tuple[str, ...] = ("#EE7733", "#0077BB", "#EE3377", "#BBBBBB", "#8C564B")
MIN_DELTA_E = 25.0  # smallest CIE76 distance between two model colors (catalog: 25.5)


def model_colors(models: Sequence[str]) -> dict[str, str]:
    """`MODEL_COLORS` plus a color for every model of `models` (display order) outside it, taken
    from `FALLBACK_MODEL_COLORS` in turn."""
    others = [m for m in models if m not in MODEL_COLORS]
    fallback = FALLBACK_MODEL_COLORS
    return MODEL_COLORS | {m: fallback[i % len(fallback)] for i, m in enumerate(others)}


SPLIT_COLORS: dict[str, str] = {
    "random": "#555555",
    "composition": "#56B4E9",  # sky blue
    "chemsys": "#0072B2",  # blue
    "sgnum": "#009E73",  # bluish green
    "pointgroup": "#F0E442",  # yellow
    "crystalsys": "#CC79A7",  # reddish purple
    "elements": "#E69F00",  # orange
    "ptgroups": "#D55E00",  # vermillion
}

# Input representation (Fig. 3): Paul Tol "high contrast" red and blue, matching the red
# (composition-only) vs blue/green (structure) families of `MODEL_COLORS`.
INPUT_COLORS: dict[str, str] = {
    "composition": "#BB5566",
    "structure": "#004488",
}

# Datasets are told apart by marker shape (their color is free for the split or model), as
# matplotlib marker codes: circle, square, triangle up, triangle down, diamond, plus, cross.
DATASET_MARKERS: dict[str, str] = {
    "jdft2d": "o",
    "phonons": "s",
    "log_gvrh": "^",
    "log_kvrh": "v",
    "perovskites": "D",
    "mp_gap": "P",
    "mp_e_form": "X",
}

# Labelled ticks of every log-scaled ratio axis (degradation, test / val, ...), within its range.
RATIO_TICKS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0)

DUPLICATE_COLOR = "#D9D9D9"  # fill of duplicate-test-set cells, drawn hatched
DUPLICATE_MARK = "†"


def duplicate_note(dataset: str, split: str, duplicate_of: str) -> str:
    """Note for a duplicate split: `† perovskites pointgroup: same test set as sgnum`."""
    return f"{DUPLICATE_MARK} {dataset} {split}: same test set as {duplicate_of}"
