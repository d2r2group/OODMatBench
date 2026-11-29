"""Public files (everything outside `dev/`) name no private cluster paths, partitions or source
archives: `hpc/` uses placeholders (`$ROOT`, `$OOD_DIR`, `<partition>`) and the models describe
their prediction sources generically."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = [
    r"/projects/d2r2",
    r"partition=d2r2",
    r"-p d2r2\b",
    r"d2r2 L40S",
    r"hondge",
    r"ardavan",
    r"emma\.tar",
    r"mahdi_",
]


@pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout"
)
def test_no_private_names_outside_dev() -> None:
    hits = subprocess.run(
        [
            *("git", "grep", "--untracked", "-I", "-n", "-i", "-E", "|".join(PRIVATE)),
            *("--", ".", ":!dev", f":!{Path(__file__).relative_to(ROOT)}"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert hits.returncode in (0, 1), hits.stderr  # 1: no match
    assert hits.stdout == ""
