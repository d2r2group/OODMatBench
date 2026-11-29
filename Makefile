# OODMatBench build entry points. Run `make help` for the list.

UV ?= uv
RUN := $(UV) run

.DEFAULT_GOAL := help
.PHONY: help install test lint typecheck format check splitcache splits ingest matbench labels targets mad features distances published train results logo sitedata site sitecheck sitesmoke clean

help: ## List targets
	@grep -hE '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

install: ## Create .venv with the package and dev tools (uv sync)
	$(UV) sync

test: ## Run the test suite
	$(RUN) pytest

lint: ## Check lint and formatting (no changes)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

typecheck: ## Type-check the package and tests (mypy, strict)
	$(RUN) mypy

format: ## Apply ruff fixes and formatting
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

check: lint typecheck test ## Lint + type check + tests (what CI runs)

splitcache: ## Stream data/Zenodo/ood.tar.gz into slim split tables (data/Zenodo/cache/split_csvs)
	$(RUN) python -m oodmatbench.splitcsv

splits: ## Check and write canonical split IDs, MatFold files, held-out groups to data/splits/ (needs splitcache)
	$(RUN) python -m oodmatbench.splits

ingest: ## Check and write archived predictions (data/Zenodo) to models/ (needs splitcache)
	$(RUN) python -m oodmatbench.ingest

matbench: ## Download the 7 Matbench datasets (JSON, ≈310 MB) to data/Zenodo/cache/matbench
	mkdir -p data/Zenodo/cache/matbench
	for d in jdft2d phonons log_gvrh log_kvrh perovskites mp_gap mp_e_form; do \
	  curl -fsSL -o data/Zenodo/cache/matbench/matbench_$$d.json.gz \
	    https://ml.materialsproject.org/projects/matbench_$$d.json.gz || exit 1; \
	done

labels: ## MatFold labels of every material (pinned .venv-matfold, see scripts/matfold_splits/README.md)
	.venv-matfold/bin/python -W ignore scripts/matfold_splits/labels.py

targets: ## Check and write data/targets/ (needs splitcache, splits, matbench, labels)
	$(RUN) python -m oodmatbench.targets

mad: ## Write the per-dataset MAD normalizer results/dataset_mad.csv (needs data/targets)
	$(RUN) python -m oodmatbench.metrics

features: ## Per-material features for split distances (pinned .venv-features, scripts/features/; KIND=magpie|sitestats)
	.venv-features/bin/python -W ignore scripts/features/featurize.py --kind $(or $(KIND),magpie)

distances: ## k-NN feature distance test/val -> train: results/split_distance.csv (needs features, ≈5 min)
	$(RUN) python -m oodmatbench.diagnostics --distances

published: ## Download the published Matbench fold MAEs of each model's reference to data/matbench_published.csv
	$(RUN) python -m oodmatbench.published --download

train: ## Train-set metrics of every run: results/metrics_train.csv (needs the git-ignored train predictions of make ingest)
	$(RUN) python -m oodmatbench.trainmetrics

results: mad ## Regenerate results/ from models/ + data/: rescore all models, CIs, split diagnostics, per-material error summaries, Matbench comparison, leaderboard.json
	$(RUN) python -m oodmatbench.scoring
	$(RUN) python -m oodmatbench.diagnostics
	$(RUN) python -m oodmatbench.permaterial
	$(RUN) python -m oodmatbench.published
	$(RUN) python -m oodmatbench.leaderboard

logo: ## Build the logo files in assets/logo/ (light/dark, with/without wordmark, favicon; SVG + PNG) from logo-source.svg; needs Typst and the Lato Black font
	$(RUN) --with fonttools --with uharfbuzz --with svgelements python assets/logo/build_logo.py

NPM ?= npm
SITE := site
# npm writes this file on every install, so it is newer than the lockfile once node_modules is current
SITE_DEPS := $(SITE)/node_modules/.package-lock.json

$(SITE_DEPS): $(SITE)/package.json $(SITE)/package-lock.json
	cd $(SITE) && $(NPM) ci --no-audit --no-fund

sitedata: ## Export results/ to the site's data (site/src/lib/data/*.json), copy the logo to site/static/logo/ and write the parity points to site/static/parity-points/
	$(RUN) python -m oodmatbench.sitedata

site: sitedata $(SITE_DEPS) ## Build the static site into site/build/ (BASE_PATH=/<repo> for a GitHub Pages project URL); preview: cd site && npm run preview
	cd $(SITE) && $(NPM) run build

sitecheck: sitedata $(SITE_DEPS) ## Site checks: prettier, svelte-check (TypeScript), vitest
	cd $(SITE) && $(NPM) run lint && $(NPM) run check && $(NPM) run test

sitesmoke: site ## Playwright smoke test of every route of the built site (vite preview; Chromium, desktop + phone width)
	cd $(SITE) && $(NPM) run test:e2e

clean: ## Remove caches and build output
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist
	find . -path ./.venv -prune -o -name __pycache__ -type d -prune -exec rm -rf {} +
