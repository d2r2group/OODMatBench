# Developing OODMatBench

How the package, data, results and site are built, and how the submission CI works. For installing the
package and submitting a model, see the [README](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) (Python ≥ 3.11; `.python-version` pins 3.12 locally).

```sh
make install   # uv sync: .venv with the oodmatbench package + pytest, ruff, mypy, matplotlib (tests)
make check     # ruff lint + format check, mypy (strict), then pytest
make format    # apply ruff fixes and formatting
make help      # all targets
```

`make splitcache` streams the MatFold split CSVs in `data/Zenodo/ood.tar.gz` once into slim tables without
structures (`data/Zenodo/cache/split_csvs/`, git-ignored, ≈2 min); `make ingest` then reads the received
prediction archives in `data/Zenodo/` (`<model>.tar.gz`; coGN and coNGN share `coGN_coNGN.tar.gz`), checks every run against the canonical split (IDs, targets, archived
metrics reproduced) and writes `models/<model>/predictions/<dataset>/<split>.csv.gz` (val/test, columns
`mat_id, set, y_pred [, y_std]`) and `models/<model>/runs.csv` (per run: set sizes, missing IDs, training
time, check results and, without archived train predictions, the run's archived train metrics; submitted models
have none); train-set predictions go to
`data/Zenodo/staging/models/` for Zenodo. `models/<model>/metadata.yml` is written by hand from the archives (schema v1 in
`oodmatbench.metadata`, with a JSON Schema copy in `schemas/metadata.schema.json` that the tests keep in step;
its `config` and `matbench` fields fill the paper's model table). It names who added the model (`submitted_by`),
the official model code, the training code (a path in this repository or a Zenodo DOI), paper DOI, license, date,
training data beyond each split's train/val sets (`external_data` models are ranked separately), the settings
(`config`, with `training` split into loss, optimizer, learning rate, epochs, batch size, …), tuning protocol and,
set only by a maintainer who reproduced the predictions, `verified` with a short note.
A model outside `oodmatbench.catalog.MODELS` (a submission) is accepted under its directory name: it is ordered
after the catalog models by input type and name (`catalog.model_order`) and takes a fallback color
(`palette.model_colors`). `oodmatbench.submission` checks a model's coverage of the grid (a prediction file
per dataset and split without train rows, train-mean fallback within its limits, `predictions.missing: none` only without missing
IDs) and lists the missing IDs with their compositions for the maintainer.

## Command-line tool

The `oodmatbench` command (installed by `uv sync`) runs the same checks and scoring as the submission CI:

```sh
uv run oodmatbench validate models/<name>   # metadata, prediction files, coverage: one line per problem, exit 1 on any
uv run oodmatbench score models/<name>      # scores it with every model in models/, prints the PR comment (≈25 s)
uv run oodmatbench load jdft2d sgnum        # train/val/test IDs, targets and labels, cached in the user cache
```

`validate` applies the submission rules (a name outside the catalog, training code inside `models/<name>/` or on
Zenodo, `verified` left null); `--curated` checks a catalog model instead. `score` writes nothing to `results/`: it rescores the model
together with the other models of `models/` (`--models`), exactly as `make results` would after merging it, and
prints its aggregates with 95 % CIs, its would-be rank within its pool (and, for an external-data model, also
among all models), its per-split and per-cell results and its missing IDs as Markdown (fewer IDs per set if the
comment would exceed GitHub's length limit); `--out DIR` also writes `DIR/<name>.md` and the same numbers, with
every missing ID, as `DIR/<name>.json`. It warns when the committed `results/` disagree with
the other models' rescored metrics (stale results). `load` (`oodmatbench.loader.load` in Python) reads from a
checkout of the repository (`--source`, default the current directory) or a raw-file base URL and caches the
tables under `$OODMATBENCH_CACHE` (default: the platform's user cache directory); structures are not published
yet.

## Submission CI and deployment

Submissions follow [CONTRIBUTING.md](CONTRIBUTING.md) (format, metadata, coverage and external-data rules,
local checks; the site's `/submit` page follows it) and `.github/pull_request_template.md` (checklist). On a pull
request that touches `models/**`, `.github/workflows/validate-submission.yml` runs on `pull_request_target`, so
the workflow file and the scoring code are always those of the base branch. It checks out the base commit,
installs the runtime dependencies only, requires every changed path to lie under one `models/<name>/` that is no
catalog model and differs from every merged model by more than letter case (`python -m oodmatbench.ci model`;
a pull request that changes a merged submission is labelled as an update), copies in only that directory from
the pull request (regular files only), runs `oodmatbench validate` and `oodmatbench score`, assembles the comment
(`python -m oodmatbench.ci comment`; submitter text in it is escaped) and posts it as one comment per pull
request, updated on every push. Nothing from the pull request is executed, which is what makes the write token
safe; `tests/test_ci.py` checks the workflow for it. `.github/workflows/test.yml` runs `make check`,
`make sitecheck` and the smoke test of a `BASE_PATH=/OODMatBench` build on every push and pull request (pull
requests that change only `models/` are left to the submission check), and `.github/workflows/deploy-site.yml`
regenerates `results/` (`make results`), builds the site and deploys it to GitHub Pages on every push to `main`
of the public repository, then commits the regenerated `results/` to `main` if they changed. All actions are pinned to commit SHAs.
The site is served at the custom domain oodmatbench.org (`site/static/CNAME`; the domain itself is set in the
repository's Pages settings, which makes `actions/configure-pages` return an empty base path, so the deployed
build has no `/<repo>` prefix).

## Splits, targets and scoring

`make splits` (needs the split cache and, for the mp_gap/mp_e_form MatFold files, the archive) writes the
canonical splits to `data/splits/<dataset>/<split>/`: `{train,val,test}_ids.txt` (validated splits where they
exist), MatFold's `matfold.json` + `matfold.summary.json`, and `held_out_groups.txt` (the test-set group labels),
plus `data/splits/excluded_ids.csv`, the IDs the validated splits drop and why. It checks each summary against its
split and the held-out labels against the test compositions first. `data/splits/AUDIT.md` records what
these checks found: validated splits are filtered originals, three IDs are missing from mp_e_form
`elements`, and perovskites `pointgroup` has the same test set as `sgnum`.

`make targets` writes `data/targets/<dataset>.csv.gz`, one row per material of the canonical dataset:
`mat_id, matbench_id, y_true, composition, sgnum, pointgroup, crystalsys, elements` (`matbench_id` as in the
`matbench` package, e.g. `mb-jdft2d-001`; `sgnum` is MatFold's space-group symbol; read with
`oodmatbench.targets.read_targets`, which keeps sodium nitride's formula `NaN`). It needs the split cache,
`data/splits/`, the Matbench datasets (`make matbench`, ≈310 MB download) and MatFold's per-material labels
(`make labels`, in the pinned environment of `scripts/matfold_splits/`). It checks first that every Matbench row
`n` is `mat<n>` with the same target and elements, and that the labels reproduce every split's test set under its
MatFold summary.

`make mad` writes `results/dataset_mad.csv`, the mean absolute deviation of each canonical dataset's target
(from `data/targets/`), which normalizes test MAEs into the headline metric. `oodmatbench.metrics` also holds
MAE, RMSE, R², the degradation ratio (OOD MAE / random MAE) and the MAE of a dummy that predicts the
split's mean training target.

`oodmatbench.bootstrap` gives these metrics 95 % test-sampling CIs by a two-stage group bootstrap (1000
resamples, fixed seed): resample a split's held-out groups (`random`: single materials), then each drawn
group's materials. Resamples depend only on the (dataset, split) and its test materials, so models scored on
the same test IDs are compared resample by resample (paired). The 95 % bootstrap CIs cover test sampling only,
not training noise, the choice of held-out groups, or overlap between test sets.

`make results` rebuilds `results/` (needs `data/splits/`, `data/targets/` and `models/`,
≈45 s): `dataset_mad.csv` as above, then `oodmatbench.scoring` scores every model in `models/` (any folder with a `metadata.yml`) on the
canonical val/test IDs; an ID a model does not predict (a material it cannot featurize, e.g. CrabNet's
single-element materials, stated as a sentence in `predictions.missing` of its `metadata.yml`) gets the split's mean
training target, for at most 5 % of a set and 300 materials of a val/test set (`predictions.MAX_FALLBACK`,
`MAX_FALLBACK_N`). `results/metrics.csv` has one row per dataset, split, set and model: set sizes,
coverage (the model's predictions / canonical IDs), the number of fallback predictions, MAE, RMSE, R², normalized MAE, the dummy's MAE and, for OOD test
sets, the degradation ratio. `results/bootstrap.csv` holds the test-set CIs of these metrics,
`results/aggregate_bootstrap.csv` the CIs of the leaderboard averages below (each resample is the same average
over the cells' resamples, so differences between models stay paired), the paired-bootstrap CIs of every pairwise
headline difference and the rank stability of each model (rank interval and the fraction of resamples with
its point rank, overall and per split), the averages of composition-only and of structure models (input type from
`metadata.yml`; degradation and R² per OOD split and over all OOD cells, with the paired composition /
structure degradation ratio), Kendall τ_b between the random-split ranking and each OOD ranking (per split
and headline, with paired CIs). `oodmatbench.diagnostics` then
writes the model-independent split diagnostics: `results/split_stats.csv` (per split: set sizes, held-out
groups, compositions per test material and their overlap with train, the train-to-test target shift as
1-Wasserstein distance and mean offset, also divided by the MAD, the fraction of test materials with an element
absent from train, the train frequency of each test material's rarest element, and the fraction of train + val
materials that carry a held-out label, which is non-zero only for the log_gvrh, log_kvrh and mp_e_form
`elements` splits), `results/held_out_groups.csv` (each held-out group with its test and train + val counts)
and `results/element_frequency.csv` (each element's train and test counts per split).
`oodmatbench.permaterial` reduces the per-material test predictions (gaps filled with the train mean, as in
scoring) to small tables for the site and the paper's figures:
`results/parity_hexbin.csv` (hexagonal-bin counts of true vs predicted values per dataset, split and model,
matplotlib's `hexbin` lattice on one extent per dataset, its target range padded by 5 %),
`results/parity_extent.csv` (that extent and the number of predictions outside it, which are not binned) and
`results/element_errors.csv` (per element, the MAE and normalized MAE over the test materials containing it).
`oodmatbench.published` writes `results/matbench_comparison.csv`: each model's random-split test MAE (with its
CI) next to the published Matbench v0.1 MAE of its closest Matbench submission (`catalog.MATBENCH_REFERENCES`;
mean, standard deviation, minimum and maximum over the 5 folds, from `data/matbench_published.csv`), both also
divided by the MAD, and their ratio. Matbench is 5-fold CV of the full dataset, ours one 70/10/20 holdout, so
this is a sanity check of the reproductions, not a like-for-like comparison. `make published` downloads the
fold MAEs from the Matbench repository at a pinned commit (network).
Last,
`oodmatbench.leaderboard` writes `results/leaderboard.json` (checked against `schemas/leaderboard.schema.json`,
from which the site's TypeScript types are generated; benchmark version `catalog.BENCHMARK_VERSION`): per model
its input type, parameter count, external-data and verified flags, rank (external-data models among themselves) and
aggregates (headline: mean normalized test MAE over all datasets × OOD splits; also random-split normalized MAE,
geometric-mean degradation ratio and median test R², since R² is unbounded below; and, as a robustness view of the
headline, the median normalized test MAE over the same cells with its rank), the same averages per
split and per dataset, all with their 95 %
test-sampling CIs and (overall and per split) rank intervals, the pairwise headline differences, and one record
per dataset, split and model with the test metrics, whether the test MAE exceeds the train-mean dummy's, their
CIs and the val metrics. Perovskites `pointgroup` has the same
test set as `sgnum`, so it appears only in the per-split records (with `duplicate_of: "sgnum"`) and in no mean.

`make distances` writes `results/split_distance.csv`, the mean distance of each split's val and test materials
to their 5 nearest train materials in standardized feature space (≈5 min). It needs the per-material feature
cache from `make features` (`data/Zenodo/cache/features/`, git-ignored), which runs
`scripts/features/featurize.py` in its own pinned environment `.venv-features` (matminer, see the script's
docstring): Magpie composition features by default (≈1 min), or with `KIND=sitestats` matminer's CrystalNN
site-statistics structure fingerprint (≈4–5 h on 10 processes). Rows of a feature set without a cache are kept
from the existing file.

`make train` writes `results/metrics_train.csv`, the train-set MAE, RMSE, R² and normalized MAE of every run
(same train-mean fallback, ≈10 s). It reads the train predictions that `make ingest` writes to the git-ignored Zenodo staging tree
(`data/Zenodo/staging/models/`); models without archived train predictions (AMMExpress) get the train
metrics of the run's own metrics file, which `make ingest` records in `models/<model>/runs.csv`, marked
`source = reported`.

## Leaderboard site

The leaderboard site is a static SvelteKit app in `site/` (Svelte 5, TypeScript, `adapter-static`; Node ≥ 20.19).
`make sitedata` exports `results/` to `site/src/lib/data/*.json` through `oodmatbench.sitedata` (the same
`oodmatbench.views` tables as the paper's figures, so site and paper show the same numbers; layout in the module
docstring), copies the logo to `site/static/logo/` and `results/leaderboard.json` and `results/metrics.csv` to
`site/static/downloads/` (the About page links them) and writes the raw test targets and predictions
(`data/targets/`, `models/`) as float32 files to `site/static/parity-points/` (≈14 MB), all git-ignored.
`make site` runs the export, installs the pinned npm dependencies when the lockfile changed and builds every
page to `site/build/` (set
`BASE_PATH=/<repo>` for a GitHub Pages project URL); `cd site && npm run preview` serves it, `npm run dev`
reloads while editing. `make sitecheck` runs Prettier, `svelte-check` and the vitest tests of the data
transforms (one of which fails when `site/src/lib/schema.gen.ts`, generated from `schemas/` by
`npm run types`, is stale); `make sitesmoke` builds the site and runs the Playwright smoke test of every route
(`site/e2e/`, desktop and phone width: no errors, no sideways scroll, external links open in a new tab, detail
pages link back to their overview, the leaderboard's numbers shown;
uses an installed Chromium, `npx playwright install chromium` once). Pages read their data on the server side
(`site/src/lib/server/data.ts`) and receive only what they show; the compare page fetches other models'
parity panels from the prerendered `/data/parity/<model>.json`. Parity panels zoom and pan together (one
view for every panel, click one to enlarge) and are binned in the browser from the task's raw points
(fetched from `/parity-points/`), with as many bins as keep the hexagons about 10 px wide at the panel's
size and zoom; Fig. S7's 40-across bins show until the points arrive. Charts are SVG
drawn by Svelte components with d3 scales (`site/src/lib/components/charts/`, data transforms in `site/src/lib/charts.ts` and
`site/src/lib/detail.ts`), prerendered and interactive after hydration. Release facts the pages link to
(paper, Zenodo DOI, public repository; null until they exist) are in `site/src/lib/release.ts`. The site's design brief (page map, palette, typography, chart conventions) is `site/DESIGN.md`,
with a static landing-page mock-up in `site/design/landing-mockup.html`.

## Training scripts

Cluster training/prediction scripts live in `hpc/`, each with its own README (with a Data section on the split
CSVs) and venv; the job scripts take the run and split directories from `$<MODEL>_ROOT` and `$OOD_DIR`; ruff lints
them too, but mypy does not, since their dependencies (torch, PyG, TensorFlow) are not installed here.
`scripts/matfold_splits/` regenerates the MatFold splits of jdft2d, phonons, perovskites, log_gvrh and
log_kvrh and writes their MatFold files to `data/splits/`; it needs its own pinned environment (see its
README), because the pymatgen version changes the symmetry labels.

