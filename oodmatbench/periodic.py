"""Periodic-table layout for the element maps (SI Fig. S8 and the site): (row, column) of each
element, 18 columns, the lanthanides and actinides in rows 7 and 8 below the main table (La-Lu,
Ac-Lr in columns 3-17). Rows and columns are 0-based; draw rows ≥ `F_ROW` shifted down by `F_GAP`
to set them apart."""

from __future__ import annotations

from oodmatbench.diagnostics import ELEMENTS

# H … Lr: the elements with a place in the table (`diagnostics.ELEMENTS` goes on to Og).
SYMBOLS: tuple[str, ...] = ELEMENTS[:103]
N_ROWS, N_COLS = 9, 18
F_ROW = 7  # first f-block row
F_GAP = 0.4


def _position(z: int) -> tuple[int, int]:
    if z <= 2:
        return 0, 0 if z == 1 else 17
    for period, (start, end) in enumerate(((3, 10), (11, 18)), start=1):
        if start <= z <= end:
            i = z - start
            return period, i if i < 2 else i + 10
    for period, start in ((3, 19), (4, 37)):
        if start <= z < start + 18:
            return period, z - start
    for period, start in ((5, 55), (6, 87)):
        if not start <= z < start + 32:
            continue
        f_row = period + 2  # 7 or 8
        if z < start + 2:
            return period, z - start
        if z < start + 17:  # La-Lu / Ac-Lr
            return f_row, z - start
        return period, z - start - 14
    raise ValueError(f"no position for Z = {z}")


def is_f_block(element: str) -> bool:
    """Whether `element` is a lanthanide or actinide (drawn in the rows below the table)."""
    return POSITIONS[element][0] >= F_ROW


POSITIONS: dict[str, tuple[int, int]] = {s: _position(z) for z, s in enumerate(SYMBOLS, start=1)}
