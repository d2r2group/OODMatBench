// Data for the task, split, model and compare pages (site/DESIGN.md §4), as pure functions of
// the exported data so vitest checks them against the export and the SI figures
// (Figs S1–S8).

import { geomean, modelOrder } from './charts';
import { isDuplicate } from './transforms';
import type {
	ByDataset,
	BySplit,
	Ci,
	DiagnosticCell,
	Difference,
	ElementMaps,
	HeldOut,
	Leaderboard,
	MatbenchRow,
	Meta,
	ModelCard,
	ModelSummary,
	OverfitRun,
	ParityPanel,
	ValTest
} from './types';

/** One point of a CI dot chart (`DotPanel`): a value with its 95 % CI on category `cat`. */
export interface DotPoint {
	cat: string;
	value: number;
	lo: number | null;
	hi: number | null;
	dim?: boolean;
	note?: string;
}

/** A named, coloured series of a CI dot chart. */
export interface DotSeries {
	name: string;
	color: string;
	points: DotPoint[];
}

/** One point: position, colour, optional dataset marker and whiskers, tooltip lines and its
 * table row (`columns`). `open` draws a ring only (e.g. author-reported values). */
export interface ScatterPoint {
	key: string;
	x: number;
	y: number;
	color: string;
	marker?: string;
	open?: boolean;
	dim?: boolean;
	xlo?: number;
	xhi?: number;
	ylo?: number;
	yhi?: number;
	head: string;
	lines: string[];
	row: string[];
}

/** One parity panel: its title (split or model), the hexbins and the test MAE. */
export interface ParityItem {
	key: string;
	title: string;
	panel: ParityPanel | undefined;
	mae: number | null;
	duplicate?: boolean;
	/** Where its raw points are (`parity-points/`), for binning in the browser. */
	source?: { dataset: string; model: string; split: string };
}

const ciPoint = (cat: string, value: number | null | undefined, ci: Ci | undefined) =>
	value == null ? [] : [{ cat, value, lo: ci?.[0] ?? null, hi: ci?.[1] ?? null }];

// ---------------------------------------------------------------------------------------------
// Tasks

/** Per-task ranking (`by_dataset`): models by OOD nMAE on `dataset` (missing last), with the
 * place by point estimate. */
export function taskRanking(
	lb: Pick<Leaderboard, 'by_dataset' | 'models'>,
	meta: Meta,
	dataset: string
): (ByDataset & { place: number | null; input: ModelSummary['input'] })[] {
	const input = Object.fromEntries(lb.models.map((m) => [m.name, m.input]));
	const order = modelOrder(lb.models, meta);
	const rows = lb.by_dataset
		.filter((r) => r.dataset === dataset)
		.sort(
			(a, b) =>
				(a.ood_nmae ?? Infinity) - (b.ood_nmae ?? Infinity) ||
				order.indexOf(a.model) - order.indexOf(b.model)
		);
	let place = 0;
	return rows.map((r) => ({
		...r,
		input: input[r.model] ?? 'structure',
		place: r.ood_nmae == null ? null : ++place
	}));
}

export interface SplitSize {
	split: string;
	n_train: number | null;
	n_val: number | null;
	n_test: number | null;
	n_held_out_groups: number | null;
	duplicate_of: string | null;
}

/** Train/val/test sizes and held-out group counts of every split of `dataset`
 * (`split_stats.csv`), in display order. */
export function splitSizes(
	stats: Record<string, string | number | null>[],
	meta: Meta,
	dataset: string
): SplitSize[] {
	const num = (v: string | number | null | undefined) => (typeof v === 'number' ? v : null);
	return meta.order.splits.flatMap((split) => {
		const r = stats.find((x) => x.dataset === dataset && x.split === split);
		if (!r) return [];
		return [
			{
				split,
				n_train: num(r.n_train),
				n_val: num(r.n_val),
				n_test: num(r.n_test),
				n_held_out_groups: num(r.n_held_out_groups),
				duplicate_of: typeof r.duplicate_of === 'string' ? r.duplicate_of : null
			}
		];
	});
}

// ---------------------------------------------------------------------------------------------
// Splits

/** The per-split diagnostics a split page lists (`split_stats.csv` columns). */
export const SPLIT_STAT_COLUMNS = [
	['n_train', 'train'],
	['n_val', 'val'],
	['n_test', 'test'],
	['n_held_out_groups', 'held-out groups'],
	['target_w1_mad', 'target shift'],
	['test_unseen_element_fraction', 'unseen element'],
	['test_rarest_element_train_fraction', 'rarest element']
] as const;

export interface SplitTaskRow {
	dataset: string;
	duplicate_of: string | null;
	stats: Record<string, number | null>;
	/** Magpie k-NN distance to train, test / val (`views.DISTANCE`). */
	distance: number | null;
	/** Aggregate degradation of the (dataset, split) cell (geometric mean over models). */
	degradation: number | null;
	degradationRange: [number, number] | null;
}

/** Per task, the diagnostics of `split` (sizes, held-out groups, shifts) and its aggregate
 * degradation cell (`diagnostics.cells`, absent on `random` and duplicates). */
export function splitTasks(
	stats: Record<string, string | number | null>[],
	cells: DiagnosticCell[],
	meta: Meta,
	split: string
): SplitTaskRow[] {
	return meta.order.datasets.flatMap((dataset) => {
		const r = stats.find((x) => x.dataset === dataset && x.split === split);
		if (!r) return [];
		const c = cells.find((x) => x.dataset === dataset && x.split === split);
		const values = Object.fromEntries(
			SPLIT_STAT_COLUMNS.map(([k]) => [k, typeof r[k] === 'number' ? r[k] : null])
		);
		return [
			{
				dataset,
				duplicate_of: typeof r.duplicate_of === 'string' ? r.duplicate_of : null,
				stats: values,
				distance: c?.test_val_ratio ?? null,
				degradation: c?.value ?? null,
				degradationRange: c ? [c.lo, c.hi] : null
			}
		];
	});
}

/** Held-out groups of `split` per task, in display order (none for `random`). */
export function heldOutGroups(heldOut: HeldOut[], meta: Meta, split: string): HeldOut[] {
	return meta.order.datasets.flatMap((d) => {
		const r = heldOut.find((h) => h.dataset === d && h.split === split);
		return r ? [r] : [];
	});
}

/** Per model, its `by_split` value of `metric` on `split` with the CI, in display order. */
export function splitModels(
	bySplit: BySplit[],
	models: Pick<ModelSummary, 'name'>[],
	meta: Meta,
	split: string,
	metric: 'degradation' | 'nmae' | 'r2'
): DotPoint[] {
	return modelOrder(models, meta).flatMap((model) => {
		const r = bySplit.find((b) => b.model === model && b.split === split);
		return r ? ciPoint(model, r[metric], r.ci[metric]) : [];
	});
}

/** The split diagnostics of Fig. S5 and Fig. 6 against which the degradation is drawn. */
export const DIAGNOSTIC_AXES = [
	{
		key: 'test_val_ratio',
		label: 'Magpie k-NN distance to train, test / val',
		log: false
	},
	{ key: 'target_w1_mad', label: 'target shift, Wasserstein-1 / MAD', log: false },
	{
		key: 'test_rarest_element_train_fraction',
		label: "train fraction of the test materials' rarest element",
		log: true
	}
] as const;
export type DiagnosticKey = (typeof DIAGNOSTIC_AXES)[number]['key'];

// ---------------------------------------------------------------------------------------------
// Models

/** A model's `by_split` `metric` per split (Fig. S3 for one model): the OOD splits for the
 * degradation, every split for nMAE and R². */
export function modelSplits(
	bySplit: BySplit[],
	meta: Meta,
	model: string,
	metric: 'degradation' | 'nmae' | 'r2'
): DotPoint[] {
	const splits = meta.order.splits.filter((s) => metric !== 'degradation' || s !== 'random');
	return splits.flatMap((split) => {
		const r = bySplit.find((b) => b.model === model && b.split === split);
		return r ? ciPoint(split, r[metric], r.ci[metric]) : [];
	});
}

/** A model's runs of Fig. S1 (train vs test nMAE, duplicates left out) and the geometric mean
 * test / train ratio over its random and its OOD runs. */
export function overfitSummary(
	runs: OverfitRun[],
	meta: Meta,
	model: string
): { runs: OverfitRun[]; random: number | null; ood: number | null; source: string | null } {
	const own = runs.filter((r) => r.model === model && !isDuplicate(meta, r.dataset, r.split));
	const gm = (xs: number[]) => (xs.length ? geomean(xs) : null);
	return {
		runs: own,
		random: gm(own.filter((r) => r.split === 'random').map((r) => r.ratio)),
		ood: gm(own.filter((r) => r.split !== 'random').map((r) => r.ratio)),
		source: own[0]?.source ?? null
	};
}

/** Our random-split MAE / the published Matbench MAE per task, with our CI ÷ the published mean
 * (Fig. S2 b), in display order. */
export function matbenchRatios(rows: MatbenchRow[], meta: Meta, model: string): DotPoint[] {
	return meta.order.datasets.flatMap((d) => {
		const r = rows.find((x) => x.model === model && x.dataset === d);
		if (!r || typeof r.ratio !== 'number' || typeof r.published_mae !== 'number') return [];
		const pub = r.published_mae;
		return [
			{
				cat: d,
				value: r.ratio,
				lo: typeof r.lo === 'number' ? r.lo / pub : null,
				hi: typeof r.hi === 'number' ? r.hi / pub : null
			}
		];
	});
}

/** A model's val (ID) and test nMAE per run (Fig. S6), duplicates left out, with the geometric
 * mean test / val ratio per split. */
export function valTestRuns(
	vt: Pick<ValTest, 'runs'>,
	meta: Meta,
	model: string
): { runs: ValTest['runs']; ratio: Record<string, number> } {
	const runs = vt.runs.filter((r) => r.model === model && !isDuplicate(meta, r.dataset, r.split));
	const ratio = Object.fromEntries(
		meta.order.splits.flatMap((s) => {
			const xs = runs.filter((r) => r.split === s).map((r) => r.ratio);
			return xs.length ? [[s, geomean(xs)]] : [];
		})
	);
	return { runs, ratio };
}

/** Human-readable training time: `3.2 h`, `45 min`. */
export function fmtDuration(seconds: number | null): string {
	if (seconds == null) return '–';
	if (seconds >= 3600) return `${(seconds / 3600).toFixed(1)} h`;
	return `${Math.max(1, Math.round(seconds / 60))} min`;
}

/** A parameter count: `11.99 M`, `96.6 k`; an en dash when not recorded. */
export function fmtParams(n: number | null): string {
	if (n == null) return '–';
	if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
	if (n >= 1e3) return `${(n / 1e3).toFixed(1)} k`;
	return String(n);
}

const pct = (x: number) => `${(x * 100).toFixed(1)} %`;

/** One cell's fallback, for tooltips: how many test materials get the split's mean training
 * target because the model has no prediction for them. */
export function fallbackText(n: number, coverage: number): string {
	const what = n === 1 ? 'test material is' : 'test materials are';
	return `${n.toLocaleString('en-US')} ${what} predicted as the split's mean training target (no model prediction; ${pct(1 - coverage)} of the test set)`;
}

/** The model card's coverage line from `models.json` `fallback` and `missing`. */
export function coverageText(card: Pick<ModelCard, 'fallback' | 'missing'>): string {
	const f = card.fallback;
	if (f.n === 0) return 'every test material predicted';
	return (
		`${f.n.toLocaleString('en-US')} test predictions in ${f.cells} of ${f.n_cells} task–split cells ` +
		`(at most ${f.max.toLocaleString('en-US')} per cell; lowest coverage ${pct(f.coverage_min)}) ` +
		`are the split's mean training target, since the model gives no prediction for them. ` +
		`Stated reason: ${card.missing}`
	);
}

// ---------------------------------------------------------------------------------------------
// Element maps (Fig. S8) and parity (Fig. S7)

/** Δ colour limit of the element maps (`figS8_elements.DELTA_LIMIT`): ×¼ … ×4. */
export const DELTA_LIMIT = 2;

export interface ElementCell {
	element: string;
	row: number;
	col: number;
	value: number | null;
	present: boolean;
	outlined: boolean;
}

/** Periodic-table cells of one element map (`split` = `random`: nMAE; else Δ = log2 ratio vs
 * random): f-block elements only where present, the f-block rows shifted down by `f_gap`;
 * `held` outlines held-out elements. */
export function elementCells(
	meta: Meta,
	maps: ElementMaps,
	split: string,
	held: string[] = []
): ElementCell[] {
	const { positions, f_row, f_gap } = meta.periodic;
	const values = split === 'random' ? maps.random : (maps.delta[split] ?? {});
	const present = new Set([...Object.keys(maps.random), ...Object.keys(values)]);
	const outlined = new Set(held);
	return Object.entries(positions).flatMap(([element, [r, c]]) => {
		const fBlock = r >= f_row;
		if (fBlock && !present.has(element)) return [];
		const v = values[element];
		return [
			{
				element,
				row: r + (fBlock ? f_gap : 0),
				col: c,
				value: v == null || !Number.isFinite(v) ? null : v,
				present: present.has(element),
				outlined: outlined.has(element)
			}
		];
	});
}

/** Vertices of matplotlib's hexbin hexagon around the origin for lattice steps sx, sy
 * (`figS7_parity.hexagon`), as an SVG path in data units. */
export function hexagon(sx: number, sy: number): [number, number][] {
	const unit: [number, number][] = [
		[0, 1],
		[0.5, 0.5],
		[0.5, -0.5],
		[0, -1],
		[-0.5, -0.5],
		[-0.5, 0.5]
	];
	return unit.map(([x, y]) => [x * sx, (y * sy) / 3]);
}

/** Visible square of a parity panel, as fractions of its extent: lower-left corner (x, y) and
 * width w (1 = whole extent). Shared by all panels, so zoom and pan stay in sync. */
export interface ParityView {
	x: number;
	y: number;
	w: number;
}

export const FULL_VIEW: ParityView = { x: 0, y: 0, w: 1 };
/** Deepest zoom: 1/50 of the extent. */
export const MIN_VIEW_WIDTH = 0.02;

const clampView = (x: number, y: number, w: number): ParityView => ({
	x: Math.min(Math.max(x, 0), 1 - w),
	y: Math.min(Math.max(y, 0), 1 - w),
	w
});

/** `view` scaled by `factor` (< 1 zooms in) about the fraction point (u, v), which stays put
 * unless the view would leave the extent. */
export function zoomView(view: ParityView, u: number, v: number, factor: number): ParityView {
	const w = Math.min(Math.max(view.w * factor, MIN_VIEW_WIDTH), 1);
	const r = w / view.w;
	return clampView(u - (u - view.x) * r, v - (v - view.y) * r, w);
}

/** Plot geometry of a parity panel in SVG units: the square plot side `S` and the margins for
 * the ticks (and, enlarged, the axis titles). */
export const PARITY_LAYOUT = {
	grid: { S: 200, l: 34, r: 8, t: 6, b: 20 },
	big: { S: 480, l: 52, r: 10, t: 10, b: 40 }
} as const;

/** Rendered width of a panel's plot square, in px, for an SVG `width` px wide. */
export function plotPixels(width: number, big = false): number {
	const g = PARITY_LAYOUT[big ? 'big' : 'grid'];
	return (width * g.S) / (g.S + g.l + g.r);
}

/** Target on-screen hexagon width, px. */
export const HEX_PX = 10;
/** Smallest gridsize (hexagons across the whole extent). */
export const MIN_GRIDSIZE = 5;

/** Gridsize for a plot `plotPx` px wide showing a view of width `w`: hexagons about `hexPx` px
 * wide, on the ladder 10·√2^k (rounded) so it changes in steps, not with every zoom event. */
export function binGridsize(plotPx: number, w: number, hexPx = HEX_PX): number {
	const k = Math.round(Math.log(plotPx / (hexPx * w) / 10) / Math.log(Math.SQRT2));
	return Math.max(MIN_GRIDSIZE, Math.round(10 * Math.SQRT2 ** k));
}

/** Fraction of the extent [lo, hi] (the target range padded by `pad` of it on each side)
 * pinned to the lower-left corner by the zoom buttons: the smallest target truncated toward
 * zero, e.g. 0.03 -> 0, -4.61 -> -4, 59.6 -> 59. */
export function zoomOrigin(lo: number, hi: number, pad: number): number {
	const min = lo + ((hi - lo) * pad) / (1 + 2 * pad);
	// rounded first, so a minimum of exactly 59 does not come back as 58.999… -> 58
	const v = Math.trunc(Number(min.toPrecision(12)));
	return Math.min(Math.max((v - lo) / (hi - lo), 0), 1);
}

/** `view` scaled by `factor` with its lower-left corner at the fraction point (o, o), kept
 * inside the extent (zooming out to the whole extent ends at the corner). */
export function zoomCorner(view: ParityView, o: number, factor: number): ParityView {
	const w = Math.min(Math.max(view.w * factor, MIN_VIEW_WIDTH), 1);
	return clampView(o, o, w);
}

/** `view` moved by (du, dv) fractions of the extent, kept inside it. */
export function panView(view: ParityView, du: number, dv: number): ParityView {
	return clampView(view.x + du, view.y + dv, view.w);
}

// ---------------------------------------------------------------------------------------------
// Compare

/** The compare page allows this many models at once. */
export const COMPARE_MIN = 2;
export const COMPARE_MAX = 4;

/** The selected models' `by_split` `metric` per split as dot series (degradation: OOD splits). */
export function compareSeries(
	bySplit: BySplit[],
	meta: Meta,
	models: string[],
	metric: 'degradation' | 'nmae' | 'r2'
): { cats: string[]; series: DotSeries[] } {
	const cats = meta.order.splits.filter((s) => metric !== 'degradation' || s !== 'random');
	const series = models.map((model) => ({
		name: model,
		color: meta.colors.models[model] ?? '#888888',
		points: modelSplits(bySplit, meta, model, metric)
	}));
	return { cats, series };
}

/** Paired bootstrap differences (`differences`) between every pair of `models`, oriented as
 * `model − vs` in the order given; a stored row the other way round is flipped (estimate and CI
 * negated, `p` = share of resamples with `model` ≥ `vs` taken as 1 − p, ties aside). */
export function pairDifferences(diffs: Difference[], models: string[]): Difference[] {
	const out: Difference[] = [];
	for (let i = 0; i < models.length; i++)
		for (let j = i + 1; j < models.length; j++) {
			const [a, b] = [models[i]!, models[j]!];
			const d = diffs.find((x) => x.model === a && x.vs === b);
			const r = diffs.find((x) => x.model === b && x.vs === a);
			if (d) out.push(d);
			else if (r)
				out.push({
					...r,
					model: a,
					vs: b,
					estimate: -r.estimate,
					ci: [r.ci[1] == null ? null : -r.ci[1], r.ci[0] == null ? null : -r.ci[0]],
					p: 1 - r.p
				});
		}
	return out;
}

/** Selection from a `?models=a,b` query: known names, in display order, at most COMPARE_MAX;
 * `fallback` when fewer than COMPARE_MIN remain. */
export function parseSelection(
	query: string | null,
	known: string[],
	fallback: string[]
): string[] {
	const want = new Set((query ?? '').split(',').map((s) => s.trim()));
	const picked = known.filter((m) => want.has(m)).slice(0, COMPARE_MAX);
	return picked.length >= COMPARE_MIN ? picked : fallback;
}
