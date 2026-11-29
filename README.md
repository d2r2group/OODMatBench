<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/logo-dark.svg">
    <img alt="OODMatBench logo" src="assets/logo/logo.svg" width="320">
  </picture>
</div>

# OODMatBench – Out-of-Distribution Benchmark for Materials Property Prediction

![Python](https://img.shields.io/badge/python-%E2%89%A53.11-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

OODMatBench measures how well machine-learning models for materials property prediction generalize to
materials unlike those they were trained on. It covers the 7 [Matbench](https://matbench.materialsproject.org/)
regression tasks (`jdft2d`, `phonons`, `log_gvrh`, `log_kvrh`, `perovskites`, `mp_gap`, `mp_e_form`), each
with 8 train/val/test splits made with [MatFold](https://github.com/d2r2group/MatFold): one random (in
distribution) split and 7 out-of-distribution splits that hold out whole compositions, chemical systems, space
groups, point groups, crystal systems, elements or periodic-table groups.

Models are ranked by their mean normalized test MAE (MAE divided by the target's mean absolute deviation) over
all tasks and out-of-distribution splits, with 95 % bootstrap CIs and rank intervals. The 95 % bootstrap CIs
cover test sampling only, not training noise, the choice of held-out groups, or overlap between test sets.

This repository holds the `oodmatbench` Python package (loading, validation and scoring), the canonical
splits and targets, the predictions of every model on the leaderboard, the computed results and the
leaderboard website.

## Installation

Clone the repository and install it with [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11):

```sh
git clone https://github.com/d2r2group/OODMatBench.git
cd OODMatBench
uv sync
```

This installs the `oodmatbench` package and command. Alternatively, run `pip install .` inside the
repository.

## Usage

Load the train/val/test IDs, targets and MatFold labels of one task and split (cached in the user cache):

```sh
uv run oodmatbench load jdft2d sgnum
```

```python
from oodmatbench.loader import load

tables = load("jdft2d", "sgnum")  # {"train": DataFrame, "val": ..., "test": ...}
```

IDs are `mat<n>`, row `n` of the Matbench dataset, so structures can be taken from Matbench. Check and score
a model directory against every model on the leaderboard:

```sh
uv run oodmatbench validate models/<name>   # metadata, prediction files and coverage
uv run oodmatbench score models/<name>      # aggregates with CIs, would-be rank, per-split results
```

## Submitting a model

> **Submissions are not accepted yet.** OODMatBench is in beta; submissions open once the accompanying paper
> is published.

A submission is a pull request that adds one directory, `models/<name>/`, with the model's val/test
predictions for every task and split, a `metadata.yml` and the training code (or a Zenodo DOI). Train one model
per task and split on its training set, and tune and select it on that split's validation set only. The
submission CI checks the files and posts the model's scores and would-be rank as a comment on the pull request.
[CONTRIBUTING.md](CONTRIBUTING.md) describes the format, the metadata and the rules in full.

## Development

[DEVELOPMENT.md](DEVELOPMENT.md) describes how the splits, targets, results and website are built, how scoring
and the bootstrap work, and how the submission CI and site deployment run.

## License

Code: MIT, see [LICENSE](LICENSE). Splits, predictions and results (`data/splits/`, `data/targets/`,
`models/*/predictions/`, `results/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Results are versioned with the benchmark (`catalog.BENCHMARK_VERSION`); v1 and v2 results are not comparable.
