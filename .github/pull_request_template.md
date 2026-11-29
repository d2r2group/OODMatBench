<!-- Submitting a model? See CONTRIBUTING.md. For other changes, delete this checklist. -->

## Model submission: `<name>`

- [ ] The pull request adds or changes only `models/<name>/` (`metadata.yml`, `predictions/` and
      the training code, unless it is on Zenodo).
- [ ] Each model was trained on its split's training set only, and tuned and selected on its
      validation set only (never on the test set).
- [ ] The training code that produced these predictions is in `models/<name>/` or on Zenodo (`training_code`).
- [ ] `training_data.external_data` is `true` if the model saw labels or structures from outside
      each split's train/val sets that may overlap the test materials (e.g. MPtrj-trained
      potentials); anything else used is declared.
- [ ] `predictions.missing` is `none`, or says which materials are skipped and why.
- [ ] `verified` is left `null`.
- [ ] `uv run oodmatbench validate models/<name>` passes and `uv run oodmatbench score
      models/<name>` runs locally.
