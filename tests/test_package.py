import re
from importlib.metadata import version

import oodmatbench
from oodmatbench.catalog import BENCHMARK_VERSION


def test_version_matches_metadata() -> None:
    assert oodmatbench.__version__ == version("oodmatbench")


def test_version_starts_with_benchmark_version() -> None:
    # Package 1.0.x belongs to benchmark v1.0; a new benchmark version needs a new package version.
    major_minor = re.match(r"\d+\.\d+", oodmatbench.__version__)
    assert major_minor is not None
    assert f"v{major_minor.group()}" == BENCHMARK_VERSION
