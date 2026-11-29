# Split audit

Checks of the canonical splits in this directory against the MatFold split CSVs they come from
(`ood.tar.gz`). On every rebuild, `make splits` rejects a validated split that is not its original minus
known IDs, and any dropped ID not in its list. `tests/test_splits.py` checks the committed files for the
exclusions and the duplicate test set.
The target and composition comparison and the 5 Å neighbour check were one-off checks, not part of the package.

## Validated splits are filtered originals

log_gvrh, log_kvrh, mp_gap and mp_e_form have a `validated/` variant of each of their 8 splits; those
variants are the canonical splits. All 32 are the original split minus a fixed set of IDs, not regenerated
splits:

- The kept rows have the same IDs, set assignment (train/val/test) and row order as the original.
  `oodmatbench.splits` rejects a validated split otherwise.
- Targets are equal to within 1.8e-15. Compositions are identical, except mp_e_form mat943, mat13234 and
  mat15978 (sodium nitride, formula `NaN`), which the validated CSVs rewrite as `Na1 N1` / `Na4 N4`.
  The canonical files use `NaN`, which is also MatFold's label.
- The IDs dropped from all 8 splits of a dataset (log_gvrh, log_kvrh 4; mp_gap 24; mp_e_form 31) are
  exactly the materials with no atom pair within 5 Å under periodic boundary conditions: their graph is
  empty at MEGNet's 5 Å cutoff. This was checked on the structures of all original materials (numpy). They are
  listed in `excluded_ids.csv` with reason `empty_graph`.

## Three IDs missing from mp_e_form `elements`

The canonical mp_e_form `elements` split has 132,718 materials; the other 7 splits have 132,721. Its
`validated/` CSV drops 3 more IDs besides the 31 empty-graph ones: mat58250 (Hg3AsO5), mat65666
(Bi2SeO6) and mat66650 (NaB(H4O3)2). All three are in the validation set of the original split. Their
structures (identical to those in the `index` CSV), targets and compositions look normal: 18–36 atoms,
minimum interatomic distance 0.76–1.75 Å. Why they were dropped is unknown. They are kept in the dataset
(`data/targets/`) and in the other 7 splits, and are listed in `excluded_ids.csv` with
`splits = elements`.

Effect: the mp_e_form `elements` validation set is 3 materials smaller. Its test set is unaffected.

## Perovskites: `sgnum` and `pointgroup` share a test set

The perovskites dataset has 5 space groups, each the only one of its point group:

| Space group | Point group | Materials |
|---|---|---|
| P4/mmm | 4/mmm | 5,629 |
| Pmm2 | mm2 | 4,310 |
| P4mm | 4mm | 3,639 |
| Pm-3m | m-3m | 3,115 |
| Pmmm | mmm | 2,235 |

Both splits hold out the same group (P4mm = 4mm), so their test sets are the same 3,639 materials.
Train ∪ val is therefore also the same, but the random validation draw differs: both splits have
13,378 train and 1,911 val materials, and only 232 of the val materials are in both. The two splits test
the same OOD task. `pointgroup` is flagged as a duplicate of `sgnum` in
`oodmatbench.catalog.DUPLICATE_TEST_SETS`: its scores are reported per split, marked as a duplicate, and
left out of every aggregate over splits (means, ranks), so the task counts once.

`elements` and `ptgroups` have the same test size (4,116 each) but share only 1,071 test materials, so
they are distinct splits. The equal size follows from the dataset's regular composition grid: the 52
cations each occur in exactly 721 materials, and every set of 6 held-out cations covers 4,116 materials.
(The anion elements N, O, F and S occur in 2,704–16,224 materials each and are never held out, so they
appear in train, val and test.)
`elements` holds out Ge, Ca, Pb, Mo, Na, K. `ptgroups` holds out groups 6 and 8 (Cr, Mo, W, Fe, Ru, Os).

No other dataset has two splits with the same test set. Totals are constant across the 8 splits of every
dataset, except mp_e_form `elements` (above).

## Related

- The `elements` splits of log_gvrh, log_kvrh and mp_e_form put materials containing a held-out
  element in train/val (log_gvrh 998/7,480, log_kvrh 1,366/6,542, mp_e_form 49,963/85,077). These
  splits took MatFold's naive branch, which first puts every material containing an outlier element (O
  and Li; mp_e_form also P) in train/val, even if it also contains a held-out element. Every test material
  has a held-out element and none of the outlier elements, so these splits test "materials with a
  held-out element and without O/Li(/P)", not unseen elements.
