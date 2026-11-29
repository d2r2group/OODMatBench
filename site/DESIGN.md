# OODMatBench site — design brief

Status: **approved** (2026-11-26). The static mock-up `site/design/landing-mockup.html` shows the landing
page; the built pages follow this brief.

The site answers one question first: **how much does each model's error grow when the test set is out
of distribution?** The headline ranking sits beside that answer, not in place of it. Every number comes
from `results/leaderboard.json` (and the other `results/` files) at build time, uses the same encodings
as the paper's figures, and shows its 95 % bootstrap CI (test sampling only; the About page says what it
leaves out).

## 1. Principles

1. **OOD first.** The landing view shows the change from the random split to each OOD split
   (degradation and normalized MAE per split); the ranking by headline OOD nMAE is the side panel.
2. **One question per view.** Charts and short tables, each with a one-line takeaway. No page shows all
   metrics at once; a metric toggle switches what a view shows.
3. **Uncertainty is always visible.** CIs as whiskers or bars, rank intervals next to ranks
   (`rank_ci`), CI values in every tooltip. Ranks whose intervals overlap are not presented as a strict
   order (no medals, no "winner" styling).
4. **Same encodings as the paper.** Model, split and input colours, dataset marker shapes, the
   log-scaled degradation axis with its dashed reference line at 1, and the duplicate-split marking (†,
   hatched grey) are those of the figures, so a reader can move between paper and site.
5. **Light by default**, dark theme selected (not an automatic colour flip), both validated.

## 2. What the site does not take from Matbench Discovery

The site must not read as a Matbench Discovery clone. Avoided:

- a single wide all-metrics table as the landing page, with heat-coloured cells;
- its page layout, navigation bar, colour scheme, dark-first look and per-model page structure;
- prize/medal styling of the top rows.

`matterviz` (Svelte; also used by Matbench Discovery) may be used for parts only: the periodic table of
per-element errors on model pages and, if needed later, structure views. It is restyled with our
tokens (§6) and does not set the overall look. License and version are checked when it is added.

## 3. What the site takes from Matbench

OODMatBench is built on the Matbench tasks, so its users know `matbench.materialsproject.org`. Taken
from it:

| Matbench | OODMatBench |
|---|---|
| "Leaderboards Per Task": one leaderboard page per task | `/datasets/[name]`: one page per Matbench task, a per-task leaderboard over the 8 splits (MAE in the task's unit, with CIs) |
| Task names `matbench_<task>` | Shown as the task's full name on dataset pages and cards, short name (`jdft2d`) elsewhere |
| Benchmark Info table: task, task type/input, target column (unit), samples, MAD, links | `/datasets` index table with the same columns (input type is always structure here; links to Matbench and the split files) |
| Landing table "best result per task", sorted by sample count | Landing "Tasks" cards, sorted by sample count, each with the best OOD model and its OOD nMAE |
| "Scaled errors" chart (MAE / MAD) | Our headline nMAE is the same scaling (test MAE / dataset MAD), said so in the tooltip and on `/about` |
| Submission page: algorithm description, references (BibTeX), user metadata, software requirements, per-task scores | `/models/[name]` metadata card with the same fields, then the per-split results |
| "How to use": install, run, submit | `/submit`: install the package, load splits, score locally, open the PR |

Not taken: its MkDocs (Material) look and sidebar navigation.

## 4. Page map

Top navigation (left: mark + wordmark; right: theme toggle, GitHub link):
**Overview · Explore · Tasks · Splits · Models · Compare · Submit · About**
At 860 px and below the links fold into a menu button (closes on navigation, Escape or a click
outside); at 300 px and below only the mark is shown.
Detail pages (`/datasets/[name]`, `/splits/[name]`, `/models/[name]`) start with a button back to
their overview ("← All tasks", "← All splits", "← All models").

| Route | Content | Figures it mirrors |
|---|---|---|
| `/` Overview | Degradation profile + ranking (§5) | Figs 2–4 |
| `/explore` | Model × split nMAE heatmap per dataset (dataset filter; task panels mark the splits with ≤ 2 held-out groups ‡ and outline the cells worse than the train-mean dummy); composition vs structure degradation and R²; rank changes random → each OOD split with τ_b; val vs test ranking agreement; degradation vs split distance | Figs 2–6 |
| `/datasets` | Task table (Matbench columns, §3), the materials left out of the tasks | – |
| `/datasets/[name]` | Per-task leaderboard (models × splits, metric toggle MAE/RMSE/R², raw/normalized), split sizes | Fig. 2 row |
| `/splits` | The 8 split types: what each holds out, split group (with why), the tasks each averages over, geometric mean degradation | – |
| `/splits/[name]` | Held-out groups per dataset (‡ badge on cells with ≤ 2 groups), split diagnostics, per-model degradation on this split | Fig. S5 |
| `/models` | Model cards: input badge, parameters, headline numbers, the median OOD nMAE (robustness view) | – |
| `/models/[name]` | Metadata card (§3), degradation and R² per split, overfit gap, Matbench comparison, val vs test, parity hexbins (synced zoom and pan, click to enlarge, binned in the browser for ~10 px hexagons at any size and zoom), per-element error map | Figs S1–S3, S6–S8 |
| `/compare` | 2–4 models: per-split bars with CIs, paired differences (`differences`), parity side by side (zoom and rebinning as on model pages) | – |
| `/submit` | Submission guide (from `CONTRIBUTING.md`) | – |
| `/about` | What OOD means here, metric definitions, what the bootstrap CIs cover (`#cis`, linked from the CI notes), what they leave out (`#uncertainty`: retraining gap, few-group cells, nested test sets), what the headline measures (`#headline`: equals the random ranking, sensitivity, median view), downloads and licences, BibTeX, paper, Zenodo DOI, benchmark version | – |

## 5. Landing page (`/`)

```
┌ header: [mark] OODMatBench            Overview Explore Tasks Splits Models Compare Submit About  ◐ ┐
│                                                                                                   │
│  How far can materials models reach out of distribution?                   benchmark v1.0         │
│  7 models · 7 Matbench tasks · 7 OOD split types (MatFold) · one 70/10/20 holdout per split       │
│                                                                                                   │
│ ┌ Degradation profile ─────────────────────────────┐  ┌ Ranking: OOD nMAE ───────────────────────┐ │
│ │ [Degradation | nMAE]   [All | Composition | Str.]│  │ rank  model         OOD nMAE   degr.     │ │
│ │  ×3 ┤                              ╱── MEGNet    │  │  1    ● coNGN   S   ├─•─┤ 0.27  ×1.56    │ │
│ │  ×2 ┤                    ╱────────╱─── SchNet …  │  │  2    ● coGN    S   ├─•─┤ 0.30  ×1.55    │ │
│ │ ×1.5┤          ╱────────╱                        │  │  …                                       │ │
│ │  ×1 ┼---•-----•----------------------------------│  │ 5–7   ● CrabNet C   ├──•──┤ 0.47 ×1.15   │ │
│ │      comp chemsys pointgr sgnum crystal elem ptgr│  │  rank interval · 95 % CI · S/C = input   │ │
│ │  easy ────┘  structural ─────────┘  element ──┘  │  └──────────────────────────────────────────┘ │
│ └──────────────────────────────────────────────────┘                                              │
│  takeaway line: structure models are more accurate overall but degrade more on element splits     │
│                                                                                                   │
│ ┌ Split types (7 OOD + random) ─ chips: name · what is held out · mean degradation ────────────┐ │
│ ┌ Tasks ─ 7 cards sorted by samples: matbench_<task> · target (unit) · n · MAD · best OOD ─────┐ │
│  footer: cite · paper · Zenodo DOI · GitHub · version                                            │
└───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Degradation profile** (main panel, ~60 % width): x = the OOD splits in the paper's order, computed
  from the data (by degradation averaged over models; now composition, chemsys, pointgroup, sgnum,
  crystalsys, elements, ptgroups), grouped under "easy", "structural", "element" brackets; y = per-split degradation
  (geometric mean over datasets, `by_split.degradation`), log axis with the figures' ratio ticks and a
  dashed line at ×1. One line per model in its colour, direct labels at the right end (de-overlapped),
  the legend always present. Toggle **nMAE** switches y to `by_split.nmae` (linear) and adds `random`
  as the first x position. Input filter dims the other group. Hover: crosshair per split, tooltip with
  every model's value and CI.
- **Ranking** (side panel): models sorted by headline OOD nMAE; columns rank (or rank interval when it
  spans more than one place), colour dot + name, input badge, OOD nMAE as a CI bar with the point
  estimate, degradation (×). Hovering a row highlights its line in the profile and vice versa. Below
  the list: "Ranks within an interval are not distinguishable at 95 %."
- **Split types** row: one chip per split (colour from the split palette) with what MatFold holds out
  and the mean degradation; links to `/splits/[name]`.
- **Tasks** grid: Matbench-style task cards (§3); links to `/datasets/[name]`.
- Duplicate split note under the profile: "† perovskites pointgroup has the same test set as sgnum and
  is excluded from every aggregate."

Width: the two panels stack below 900 px (ranking first on phones, then the profile); 16 px gutters,
no horizontal page scroll. Charts redraw to container width. The ranking table fits its panel: below
400 px of panel width it drops the nMAE column (the CI dot shows it), below 300 px the badges go
under the model name, and anything narrower scrolls inside the panel.

## 6. Visual identity

### Logo and favicon

`assets/logo/`, built from `logo-source.svg` by `make logo`: `logo.svg` / `logo-dark.svg` (mark +
wordmark) on `/about`, `mark.svg` / `mark-dark.svg` (the purple D around a molecule with a gold atom)
in the header, `favicon.svg` (the mark on a white rounded square) plus `favicon-32.png`,
`favicon-180.png` (Apple touch: square corners, iOS rounds it) and `favicon-512.png`. The dark
variants use white ink and the dark-theme accent `#A77BEB` for the purple. The build copies them into
`site/static/`.

### Colour tokens

From the logo: d2r2 purple `#751ED7` (accent); gold `#EDB900`, a little darker than the logo's
`#FFCC02` (highlight fills only, never text: 1.8:1 on white); ink `#1E1B2E`.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#FBFAFD` | `#100E18` | page |
| `--surface` | `#FFFFFF` | `#16141F` | panels, chart surface |
| `--surface-2` | `#F4F2F8` | `#1D1A28` | table stripes, chips |
| `--line` | `#E4E1EC` | `#2C2839` | borders, grid |
| `--ink` | `#1E1B2E` | `#EEEBF5` | primary text |
| `--ink-2` | `#4A4560` | `#C4BFD3` | secondary text |
| `--muted` | `#6E6987` | `#9690AB` | axis labels, captions |
| `--accent` | `#751ED7` | `#A77BEB` | links, active nav, focus ring |
| `--accent-soft` | `#F1E9FC` | `#2A1D45` | selected row, active toggle |
| `--gold` | `#EDB900` | `#F2C94C` | OOD highlight bar under the hero, focus/selection fills |

Theme: `prefers-color-scheme` by default, overridden by the toggle (`data-theme` on `<html>`,
remembered in `localStorage`, wrapped in try/catch).

### Chart colours (identical to the paper's figures)

| Models (Tol "muted"; composition-only reds, structure greens/blues/purples) | |
|---|---|
| CrabNet `#CC6677` · AMMExpress `#882255` | composition |
| MEGNet `#999933` · SchNet `#117733` · CGCNN `#44AA99` · coGN `#88CCEE` · coNGN `#332288` · ALIGNN `#AA4499` | structure |

Splits (Okabe–Ito, `random` dark grey): random `#555555`, composition `#56B4E9`, chemsys `#0072B2`,
sgnum `#009E73`, pointgroup `#F0E442`, crystalsys `#CC79A7`, elements `#E69F00`, ptgroups `#D55E00`.
Input: composition `#BB5566`, structure `#004488`. Dataset markers: jdft2d ●, phonons ■, log_gvrh ▲,
log_kvrh ▼, perovskites ◆, mp_gap ✚ (P), mp_e_form ✖ (X). Duplicate cells: `#D9D9D9`, hatched, †.

Colours are fixed per name, never per position. The site reads them from the data export (the
package holds the one copy that figures and site both use), not from a hand-kept CSS list.

Palette check (dataviz validator, light surface `#FCFCFB`, dark `#16141F`): every adjacent pair of
both palettes is distinguishable under colour-vision deficiency (worst ΔE 13.7 models, 13.1 splits)
and with normal vision (≥ 15.6). They fail the lightness/chroma bands and some marks are below 3:1
against the surface. Light: coGN `#88CCEE` 1.7:1, CGCNN 2.7:1, MEGNet 2.9:1, pointgroup `#F0E442`
1.3:1, elements 2.2:1, composition 2.3:1, crystalsys 3.0:1. Dark: coNGN `#332288` 1.5:1, AMMExpress
`#882255` 2.1:1, random `#555555` 2.4:1. The hex values stay as they are
(paper agreement). Relief, required wherever these colours draw marks:

- marks get a 1 px ring in `--ink` at 40 % opacity (light) or `--ink` at 60 % (dark), so pale and dark
  marks keep an edge;
- lines are direct-labelled and every chart has a legend and a table view (identity never by colour
  alone);
- text never wears a series colour; labels use `--ink`/`--ink-2` with a colour dot beside them. The one
  exception is the input badge (`C`/`S`), drawn in the input colour on light (4.6:1 and 9.6:1) and in
  lighter variants on dark (composition `#E08A99`, structure `#6FA3DD`, ≥ 6.9:1).

### Typography

- **Display**: Lato 900 (the wordmark's face), for the hero line and page titles only.
- **Text and UI**: IBM Plex Sans 400/500/600.
- **Numbers**: IBM Plex Mono for tables and tooltips, `font-variant-numeric: tabular-nums`.
- Self-hosted (`@fontsource/*` packages); no Google Fonts request from the deployed site. Scale 14 /
  16 (body) / 20 / 28 / 40 px; line height 1.5 for text, 1.2 for headings.

The paper uses Libertinus Serif; the site deliberately uses a sans face for screen reading.

## 7. Chart conventions

- Library: SVG drawn by Svelte components with d3 scales (`d3-scale`, `d3-scale-chromatic` for
  the heatmaps' cividis), prerendered, so every chart is static SVG without JS and interactive after
  hydration.
- Degradation always on a log axis (ticks 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 8, written "×1.5"), dashed
  reference line at ×1. nMAE and R² linear. R² aggregates are medians, degradation aggregates
  geometric means, and the axis titles say so.
- CIs: thin whiskers (points) or a light band (bars); tooltips show "0.273 [0.249, 0.300]".
- Marks: 2 px lines, ≥ 8 px markers with a 2 px surface ring, 4 px rounded bar ends, recessive grid
  (`--line`), no chart borders.
- Duplicate split (perovskites pointgroup): hatched grey cell with † and the note "same test set as
  sgnum"; never part of an aggregate.
- Split order everywhere: random first, then OOD splits by mean degradation (as in the paper).
- Hover layer on every chart (crosshair + tooltip for lines, per-mark tooltips for cells/dots); hit
  targets larger than the marks; keyboard focus moves between marks; each chart has a "table" toggle.
- Controls sit in one row above the chart they control (metric toggle, dataset filter, input filter).

## 8. Components

Header/nav, theme toggle, segmented toggle, input badge (`C` composition / `S` structure with full name
in the tooltip), rank cell (single rank or interval "5–7"), CI bar, split chip, task card, model card,
heatmap, line profile, slope chart (rank changes), tooltip, table view, footnote (†).

## 9. Data the landing page needs

From `results/leaderboard.json`: `models[]` (`name`, `input`, `ood_nmae`, `degradation`, `ood_r2`,
`rank`, `rank_ci`, `ci`), `by_split[]` (`model`, `split`, `nmae`, `degradation`, `ci`), `splits[]`,
`datasets[]` (`matbench_name`, `target`, `unit`, `n`, `mad`), `by_dataset[]` (best OOD model per task),
`duplicates[]`. The split descriptions and the easy/structural/element grouping are site text, kept in
one place in the data export.

## 10. Mock-up

`site/design/landing-mockup.html` is a single static file (open it in a browser): the landing page
with the tokens, type and chart conventions above, drawn with plain SVG from a snapshot of
`results/leaderboard.json` embedded in the file (2026-11-26). It is a design reference, not part of the
build; the real pages read the data at build time.
