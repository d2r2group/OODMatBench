# Submitting a model to OODMatBench

> **Submissions are not accepted yet.** OODMatBench is in beta; submissions open once the
> accompanying paper is published. This guide describes the procedure so that a model can be
> prepared for it.

A submission is a pull request that adds one directory, `models/<name>/`, with the model's
predictions, a metadata file and, unless it is on Zenodo, the training code. The scores are recomputed from the predictions by the same code
that scores the models already on the leaderboard; nothing you report yourself is used.

```
models/<name>/
  metadata.yml
  predictions/<task>/<split>.csv.gz     one file per task and split (7 × 8 = 56 files)
  code/                                 the training code (or a Zenodo DOI in metadata.yml)
```

`<name>` is the model's name as the leaderboard shows it: letters, digits and `. _ + -`, starting
with a letter or digit, at most 64 characters, and not the name of a model already listed (letter
case is ignored: `crabnet` is taken by `CrabNet`). A later pull request that changes your own
merged `models/<name>/` is checked the same way and labelled as an update in its comment.

## 1. Train on the splits

The benchmark has 7 tasks (`jdft2d`, `phonons`, `log_gvrh`, `log_kvrh`, `perovskites`, `mp_gap`,
`mp_e_form`; the Matbench datasets of the same names) and 8 splits per task: `random` (in
distribution) and the out-of-distribution splits `composition`, `chemsys`, `sgnum`, `pointgroup`,
`crystalsys`, `elements` and `ptgroups`, each a single 70/10/20 train/val/test holdout made with
MatFold.

Train one model per task and split on its training set only. Tune hyperparameters and select
models (early stopping, checkpoints) on that split's validation set, never on its test set. The
validation set is a random draw (in distribution) by design; only the test set is out of
distribution.

```sh
uv sync
uv run oodmatbench load jdft2d sgnum    # train/val/test IDs, targets and MatFold labels, cached
```

In Python, `oodmatbench.loader.load("jdft2d", "sgnum")` returns the three tables. The IDs are
`mat<n>`, row `n` of the Matbench dataset (the tables' `matbench_id` column: `mat0` is
`mb-jdft2d-001`), so structures can be taken from Matbench until the benchmark's Zenodo record
publishes them. Targets are in the
Matbench units.

## 2. Write the predictions

One gzipped CSV per task and split, `models/<name>/predictions/<task>/<split>.csv.gz`:

```
mat_id,set,y_pred
mat3,val,138.02
mat171,test,59.84
```

- `set` is `val` or `test`. Predict every validation and test ID of the split. Training-set
  predictions do not go into the pull request.
- `y_pred` is a finite number in the target's units. An optional `y_std` column holds a predicted
  standard deviation (non-negative).
- Each ID appears once, and only IDs of the split's own val/test sets are allowed.

**Missing predictions.** Every model is scored on all canonical validation and test IDs. An ID
without a prediction (a material the model cannot featurize) is predicted as the split's mean
training target, for at most 5 % and at most 300 materials of each (task, split, set); more fails
the check. `metadata.yml` states which materials are skipped and why, and a maintainer checks that
the reason is valid and explains every missing ID, so the fallback cannot be used to skip hard
materials. The model page shows the number of fallback predictions and the stated reason, and
the leaderboard's cell tooltips show them per task and split.

## 3. Describe the model

`models/<name>/metadata.yml` (JSON Schema: `schemas/metadata.schema.json`; any model in `models/`
is an example):

```yaml
name: MyModel                   # the directory name
input: structure                # composition or structure
submitted_by:                   # who adds the model to OODMatBench (the model's authors are in paper)
  - name: Ada Lovelace
    orcid: 0000-0002-1825-0097  # optional
description: One or two sentences on what the model is.
model_code: https://github.com/them/mymodel  # the model's official implementation, or null
training_code:                  # the code that made these predictions (see below)
  location: models/MyModel/code/  # inside this directory, or a Zenodo DOI 10.5281/zenodo.<n>
  notes: framework versions etc. (optional)
paper: 10.1234/abcd             # DOI, or null
license: MIT                    # of model_code (else training_code), an SPDX identifier if any
date: 2027-01-15                # when the predictions were made
training_data:
  external_data: false          # see below
  declaration: none             # or what else the model uses beyond each split's train/val sets
tuning: how hyperparameters were chosen (each split's train and val sets only)
config:
  representation: "crystal graph: 12 nearest neighbours within 8 Å"  # the kind first, then details
  architecture: model and size
  training:                     # loss and optimizer required, the others where they apply
    loss: MAE
    target_scaling: standardized
    optimizer: Adam
    learning_rate: 5e-4, linear decay to 1e-5
    epochs: 800
    batch_size: 64
  selection: how the final model was picked (e.g. best validation MAE)
matbench:
  reference: null               # your Matbench v0.1 entry, matbench_v0.1_<name>, if any
  deviations: how these runs differ from that entry ("none" if they don't)
n_params: 1234567               # or null
hardware: 1x NVIDIA A100
train_time: about 2 GPU hours per task and split
predictions:
  source: how the files were produced (script, checkpoint)
  id_mapping: how rows map to mat_id
  y_std: none                   # or what y_std means
  train_set: not archived
  missing: none                 # or a sentence: which materials are skipped and why
verified: null                  # set by a maintainer only
```

**External data.** Set `external_data: true` if the model was trained or pretrained on labels or
structures from outside each split's train/val sets that may overlap the test materials, for
example a universal interatomic potential trained on Materials Project data (MPtrj), which
overlaps the MP-derived tasks. These models are ranked in a separate table. Pretrained element
embeddings without target labels (e.g. mat2vec) are allowed with `external_data: false`; declare
them in `declaration`, which is `none` if the model uses nothing beyond each split's train/val
sets.

**Training code.** `training_code` points to the code that made your predictions, so that a
maintainer can rerun it: either a directory or file inside your `models/<name>/` (part of the pull
request; `oodmatbench validate` checks that it exists) or a Zenodo record (its DOI). Links to other
repositories are not accepted, since they can change or disappear; the model's own repository goes
in `model_code`.

**Verified.** A maintainer may rerun your training code and reproduce your predictions on at least
one task and split; the model is then marked verified (✓) and the maintainer fills in `verified`,
with a short note shown on the model page. A submission leaves it `null`.

## 4. Check and score locally

```sh
uv run oodmatbench validate models/<name>   # every problem at once, exit code 1 on any
uv run oodmatbench score models/<name>      # the comment the pull request will get (≈25 s)
```

`validate` checks the metadata, every prediction file, the coverage and the missing-prediction
limits. `score` scores the model together with every model in `models/`, exactly as the
leaderboard will after merging, and prints its aggregates with 95 % confidence intervals, its
would-be rank, its per-split and per-cell results and its missing IDs; `--out DIR` also writes
them as Markdown and JSON. It writes nothing to `results/`.

## 5. Open the pull request

The pull request changes only `models/<name>/` and holds regular files only. The automated check
runs the workflow and scoring code of the target branch, never the pull request's versions, on
your directory, which it reads as data and never executes (it does not take any other file from
the pull request, and fails if the pull request changes one). It posts the result as a comment,
updated on every push. A maintainer then checks the code link, the metadata and, if any,
the reason for missing predictions, and merges. After the merge the results are regenerated and
the model appears on the site.

Test labels are public (they are the Matbench targets), so the benchmark relies on the honour
system and the required code link, as Matbench does.
