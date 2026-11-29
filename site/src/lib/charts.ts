// Data for the charts of the Overview and Explore pages (site/DESIGN.md §5, §7), as pure functions
// of the exported data, so vitest checks them against the export and the paper's figures
// (Figs 2–6), and small geometry helpers.

import { fewGroups, fmt, oodSplits } from './transforms';
import type {
	BySplit,
	Ci,
	Dataset,
	Diagnostics,
	Input,
	InputRow,
	Meta,
	ModelSummary,
	Ranks,
	Run,
	ValTest
} from './types';

/** Group label of the headline (every aggregate OOD cell) next to the splits (`views.ALL_OOD`). */
export const ALL_OOD = 'all OOD';
/** The heatmap panel of the means over datasets (`by_split`; duplicates left out). */
export const MEAN = 'mean';

/** Geometric mean (degradation aggregates); NaN for no values. */
export function geomean(xs: number[]): number {
	if (!xs.length) return Number.NaN;
	return Math.exp(xs.reduce((s, x) => s + Math.log(x), 0) / xs.length);
}

/** Offsets of `n` items spread evenly over `width` around 0 (`style.dodge`). */
export function dodge(n: number, width = 0.8): number[] {
	return Array.from({ length: n }, (_, i) => (i - (n - 1) / 2) * (width / n));
}

/** Positions of direct labels at `ys`, pushed apart to at least `gap` and kept inside [lo, hi]
 * where the room allows; same order as `ys`. */
export function deoverlap(ys: number[], gap: number, lo = -Infinity, hi = Infinity): number[] {
	const order = ys.map((y, i) => [y, i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
	const pos = order.map(([y]) => y);
	for (let k = 0; k < 100; k++) {
		let moved = false;
		for (let i = 1; i < pos.length; i++) {
			const d = pos[i]! - pos[i - 1]!;
			if (d < gap - 1e-9) {
				const shift = (gap - d) / 2;
				pos[i]! += shift;
				pos[i - 1]! -= shift;
				moved = true;
			}
		}
		const room = hi - lo >= gap * (pos.length - 1);
		if (room && pos.length) {
			const under = lo - pos[0]!;
			if (under > 0) for (let i = 0; i < pos.length; i++) pos[i]! += under;
			const over = pos[pos.length - 1]! - hi;
			if (over > 0) for (let i = 0; i < pos.length; i++) pos[i]! -= over;
		}
		if (!moved) break;
	}
	const out = new Array<number>(ys.length);
	order.forEach(([, i], k) => (out[i] = pos[k]!));
	return out;
}

/** SVG path of a dataset marker (matplotlib codes of `meta.markers`: o s ^ v D P X) of radius
 * about `r`, centred on the origin. */
export function markerPath(marker: string, r: number): string {
	const poly = (pts: [number, number][]) =>
		`M${pts.map(([x, y]) => `${round(x)},${round(y)}`).join('L')}Z`;
	const plus = (a: number, t: number): [number, number][] => [
		[-t, -a],
		[t, -a],
		[t, -t],
		[a, -t],
		[a, t],
		[t, t],
		[t, a],
		[-t, a],
		[-t, t],
		[-a, t],
		[-a, -t],
		[-t, -t]
	];
	const rotate = (pts: [number, number][], deg: number): [number, number][] => {
		const c = Math.cos((deg * Math.PI) / 180);
		const s = Math.sin((deg * Math.PI) / 180);
		return pts.map(([x, y]) => [x * c - y * s, x * s + y * c]);
	};
	switch (marker) {
		case 's':
			return poly([
				[-0.85 * r, -0.85 * r],
				[0.85 * r, -0.85 * r],
				[0.85 * r, 0.85 * r],
				[-0.85 * r, 0.85 * r]
			]);
		case '^':
			return poly([
				[0, -1.15 * r],
				[r, 0.65 * r],
				[-r, 0.65 * r]
			]);
		case 'v':
			return poly([
				[0, 1.15 * r],
				[r, -0.65 * r],
				[-r, -0.65 * r]
			]);
		case 'D':
			return poly([
				[0, -1.1 * r],
				[1.1 * r, 0],
				[0, 1.1 * r],
				[-1.1 * r, 0]
			]);
		case 'P':
			return poly(plus(1.05 * r, 0.38 * r));
		case 'X':
			return poly(rotate(plus(1.1 * r, 0.36 * r), 45));
		default:
			return `M${round(r)},0A${round(r)},${round(r)} 0 1 1 ${round(-r)},0A${round(r)},${round(r)} 0 1 1 ${round(r)},0Z`;
	}
}

function round(v: number): number {
	return Math.round(v * 100) / 100 || 0;
}

/** `digits` significant digits as in Fig. 2 (`0.89`, `0.031`, `1.2`); whole numbers from
 * 10^digits on (`123`), a true minus sign. */
export function sig(v: number | null | undefined, digits = 2): string {
	if (v == null || !Number.isFinite(v)) return '–';
	if (v === 0) return '0';
	const s = Math.abs(v) >= 10 ** digits ? Math.round(v).toString() : v.toPrecision(digits);
	return s.replace(/^-/, '−');
}

/** At most `max` round values (1, 2, 3, 5 × 10^k) in [vmin, vmax] for a log colour scale, evenly
 * thinned; the rounded ends if fewer than two fall inside (`fig2_heatmaps.colorbar_ticks`). */
export function logTicks(vmin: number, vmax: number, max = 4): number[] {
	const lo = Math.floor(Math.log10(vmin));
	const hi = Math.ceil(Math.log10(vmax));
	const nice: number[] = [];
	for (let k = lo; k <= hi; k++) for (const m of [1, 2, 3, 5]) nice.push(Number(`${m}e${k}`));
	const inside = nice.filter((t) => vmin <= t && t <= vmax);
	if (inside.length < 2) return [Number(sig(vmin)), Number(sig(vmax))];
	const step = Math.ceil(inside.length / max);
	return inside.filter((_, i) => i % step === 0);
}

/** Whether dark text reads better than light on `color` (`#rrggbb` or `rgb(r, g, b)`), by the
 * figures' rule (`style.text_color`: relative luminance of the sRGB values > 0.45). */
export function darkTextOn(color: string): boolean {
	let rgb: number[];
	const m = color.match(/^rgb\((\d+),\s*(\d+),\s*(\d+)\)$/);
	if (m) rgb = m.slice(1).map(Number);
	else {
		const h = color.replace('#', '');
		rgb = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
	}
	const [r = 0, g = 0, b = 0] = rgb.map((c) => c / 255);
	return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45;
}

/** Models with their input and the per-split aggregates: what the profile and Fig. 3 read. */
export interface InputModels {
	models: Pick<ModelSummary, 'name' | 'input'>[];
	by_split: BySplit[];
}

/** Names of `models` in display order (`meta.order.models`; unknown names last, alphabetically). */
export function modelOrder(models: Pick<ModelSummary, 'name'>[], meta: Meta): string[] {
	const pos = (m: string) => {
		const i = meta.order.models.indexOf(m);
		return i < 0 ? meta.order.models.length : i;
	};
	return models.map((m) => m.name).sort((a, b) => pos(a) - pos(b) || a.localeCompare(b));
}

// ---------------------------------------------------------------------------------------------
// Overview: degradation profile (Figs 2–4, DESIGN.md §5)

export type ProfileMetric = 'degradation' | 'nmae';

export interface ProfilePoint {
	split: string;
	value: number;
	ci: Ci | undefined;
}

export interface ProfileSeries {
	model: string;
	input: Input;
	points: ProfilePoint[];
}

/** Per model, its `by_split` `metric` over the splits of the profile: the OOD splits for the
 * degradation, `random` first for nMAE. */
export function profile(
	lb: InputModels,
	meta: Meta,
	metric: ProfileMetric
): { splits: string[]; series: ProfileSeries[] } {
	const splits = metric === 'degradation' ? oodSplits(meta) : meta.order.splits;
	const input = Object.fromEntries(lb.models.map((m) => [m.name, m.input]));
	const series = modelOrder(lb.models, meta).map((model) => ({
		model,
		input: input[model] ?? 'structure',
		points: splits.flatMap((split) => {
			const r = lb.by_split.find((b) => b.model === model && b.split === split);
			const value = r?.[metric];
			return r && value != null ? [{ split, value, ci: r.ci[metric] }] : [];
		})
	}));
	return { splits, series };
}

/** Contiguous runs of `splits` in the same split group (`meta.splits[].group`), for the
 * brackets under the x axis: the group's label and its first and last index. */
export function groupSpans(
	meta: Meta,
	splits: string[]
): { label: string; from: number; to: number }[] {
	const groupOf = Object.fromEntries(meta.splits.map((s) => [s.name, s.group]));
	const labelOf = Object.fromEntries(meta.split_groups.map((g) => [g.name, g.label]));
	const spans: { label: string; from: number; to: number; group: string }[] = [];
	splits.forEach((s, i) => {
		const g = groupOf[s] ?? s;
		const last = spans.at(-1);
		if (last && last.group === g) last.to = i;
		else spans.push({ group: g, label: labelOf[g] ?? g, from: i, to: i });
	});
	return spans.map(({ label, from, to }) => ({ label, from, to }));
}

/** Range over models of each input group's `by_split` degradation on the splits of `group`
 * (e.g. "element"), for the profile's takeaway; groups without values are left out. */
export function degradationRange(
	lb: InputModels,
	meta: Meta,
	group: string
): { input: Input; lo: number; hi: number; n: number }[] {
	const splits = new Set(meta.splits.filter((s) => s.group === group).map((s) => s.name));
	const inputs: Input[] = ['composition', 'structure'];
	return inputs.flatMap((input) => {
		const members = new Set(lb.models.filter((m) => m.input === input).map((m) => m.name));
		const vals = lb.by_split
			.filter((r) => members.has(r.model) && splits.has(r.split) && r.degradation != null)
			.map((r) => r.degradation as number);
		return vals.length
			? [{ input, lo: Math.min(...vals), hi: Math.max(...vals), n: members.size }]
			: [];
	});
}

// ---------------------------------------------------------------------------------------------
// Explore (a): model × split heatmap per task (Fig. 2)

export type CellMetric = 'nmae' | 'mae' | 'rmse' | 'r2' | 'degradation';
/** Cell metrics of the mean panel: MAE and RMSE are in the task's unit and have no mean. */
export const MEAN_METRICS: CellMetric[] = ['nmae', 'r2', 'degradation'];

/** The parts of a run the heatmap needs (the Explore page ships only these). */
export type RunCell = Pick<
	Run,
	| 'dataset'
	| 'split'
	| 'model'
	| 'duplicate_of'
	| 'test'
	| 'worse_than_dummy'
	| 'test_ci'
	| 'n_fallback'
	| 'coverage'
>;

export interface HeatCell {
	model: string;
	split: string;
	value: number | null;
	ci: Ci | undefined;
	duplicate: boolean;
	best: boolean;
	/** Test IDs given the train-mean fallback and the test coverage (task panels only). */
	fallback: { n: number; coverage: number } | null;
	/** Test MAE above the train-mean dummy's (task panels only). */
	worse: boolean;
	/** Held-out groups if at most `meta.few_groups_max` (task panels only). */
	fewGroups: number | undefined;
}

export interface Heatmap {
	models: string[];
	splits: string[];
	rows: HeatCell[][];
	/** Colour domain over the non-duplicate cells (R²: lower end clipped at 0). */
	domain: [number, number];
	log: boolean;
	higherIsBetter: boolean;
}

/** Model × split `metric` of one task (`dataset`) or the means over tasks (`MEAN`, from
 * `by_split`), in display order. `best` marks the lowest error (highest R², least degradation)
 * per split, never on a duplicate split (Fig. 2: lowest nMAE bold). */
export function heatmap(
	data: { models: Pick<ModelSummary, 'name'>[]; by_split: BySplit[]; results: RunCell[] },
	meta: Meta,
	dataset: string,
	metric: CellMetric
): Heatmap {
	const models = modelOrder(data.models, meta);
	const splits = meta.order.splits;
	const dup = new Set(meta.duplicates.filter((d) => d.dataset === dataset).map((d) => d.split));
	type Value = Pick<HeatCell, 'value' | 'ci' | 'fallback' | 'worse'>;
	const none: Value = { value: null, ci: undefined, fallback: null, worse: false };
	const cell = (model: string, split: string): Value => {
		if (dataset === MEAN) {
			const r = data.by_split.find((b) => b.model === model && b.split === split);
			if (!r || metric === 'mae' || metric === 'rmse') return none;
			return { value: r[metric], ci: r.ci[metric], fallback: null, worse: false };
		}
		const r = data.results.find(
			(x) => x.dataset === dataset && x.model === model && x.split === split
		);
		if (!r) return none;
		return {
			value: r.test[metric],
			ci: r.test_ci[metric],
			fallback: { n: r.n_fallback, coverage: r.coverage },
			worse: r.worse_than_dummy
		};
	};
	const higherIsBetter = metric === 'r2';
	const rows = models.map((model) =>
		splits.map((split) => ({
			model,
			split,
			...cell(model, split),
			duplicate: dup.has(split),
			fewGroups: dataset === MEAN ? undefined : fewGroups(meta, dataset, split),
			best: false
		}))
	);
	splits.forEach((split, j) => {
		if (dup.has(split)) return;
		const col = rows.map((r) => r[j]!).filter((c) => c.value != null);
		if (!col.length) return;
		const pick = higherIsBetter ? Math.max : Math.min;
		const best = pick(...col.map((c) => c.value as number));
		col.find((c) => c.value === best)!.best = true;
	});
	const vals = rows
		.flat()
		.filter((c) => !c.duplicate && c.value != null)
		.map((c) => c.value as number);
	let lo = vals.length ? Math.min(...vals) : 1;
	let hi = vals.length ? Math.max(...vals) : 1;
	if (metric === 'r2') lo = Math.min(Math.max(lo, 0), hi - 0.01);
	if (lo === hi) [lo, hi] = [lo * 0.95, hi * 1.05];
	return { models, splits, rows, domain: [lo, hi], log: metric !== 'r2', higherIsBetter };
}

/** Cell label of the heatmap: two significant digits (Fig. 2), R² with two decimals. */
export function cellLabel(metric: CellMetric, v: number | null): string {
	if (v == null) return '–';
	return metric === 'r2' ? fmt(v, 2) : sig(v, metric === 'mae' || metric === 'rmse' ? 3 : 2);
}

/** For each split, the model with the best cell of `hm` (`best`), and how often each model is
 * best, for the heatmap's takeaway. */
export function bestCounts(hm: Heatmap): { model: string; n: number }[] {
	const counts = new Map<string, number>();
	for (const row of hm.rows)
		for (const c of row) if (c.best) counts.set(c.model, (counts.get(c.model) ?? 0) + 1);
	return [...counts]
		.map(([model, n]) => ({ model, n }))
		.sort((a, b) => b.n - a.n || hm.models.indexOf(a.model) - hm.models.indexOf(b.model));
}

// ---------------------------------------------------------------------------------------------
// Explore (b): composition vs structure models (Fig. 3)

export type InputMetric = 'degradation' | 'r2';

export interface InputGroupSeries {
	input: Input;
	members: string[];
	/** Pooled over the group's models and datasets, with the 95 % CI. */
	points: { group: string; estimate: number; lo: number; hi: number }[];
	/** Faint points: each member model's own `by_split` value. */
	models: { model: string; group: string; value: number }[];
}

/** Composition-only vs structure models per OOD split and over all OOD cells (`input.json`,
 * the `input` rows of `aggregate_bootstrap.csv`), as Fig. 3: degradation geometric mean, R²
 * median. */
export function inputComparison(
	rows: InputRow[],
	lb: InputModels,
	meta: Meta,
	metric: InputMetric
): { groups: string[]; series: InputGroupSeries[] } {
	const groups = [...oodSplits(meta), ALL_OOD];
	const inputs: Input[] = ['composition', 'structure'];
	const series = inputs
		.filter((input) => rows.some((r) => r.model === input))
		.map((input) => {
			const members = modelOrder(
				lb.models.filter((m) => m.input === input),
				meta
			);
			const points = groups.flatMap((group) => {
				const r = rows.find((x) => x.model === input && x.metric === metric && x.group === group);
				return r ? [{ group, estimate: r.estimate, lo: r.lo, hi: r.hi }] : [];
			});
			const models = lb.by_split.flatMap((b) => {
				const v = b[metric];
				return members.includes(b.model) && groups.includes(b.split) && v != null
					? [{ model: b.model, group: b.split, value: v }]
					: [];
			});
			return { input, members, points, models };
		});
	return { groups, series };
}

/** The paired composition / structure degradation ratio (`degradation_ratio` rows) of `group`. */
export function inputRatio(rows: InputRow[], group: string): InputRow | undefined {
	return rows.find((r) => r.metric === 'degradation_ratio' && r.group === group);
}

// ---------------------------------------------------------------------------------------------
// Explore (c): rank changes random → each OOD split (Fig. 4)

export interface RankPoint {
	group: string;
	rank: number;
	lo: number;
	hi: number;
	p_rank: number;
}

/** Per model, its rank (with the 95 % rank interval) on `random`, each OOD split and the headline
 * (`ALL_OOD`); τ_b of each OOD ranking vs the random one. */
export function rankChanges(
	ranks: Ranks,
	meta: Meta
): {
	groups: string[];
	series: { model: string; points: RankPoint[] }[];
	tau: Record<string, { estimate: number; lo: number; hi: number }>;
	nModels: number;
} {
	const groups = [...meta.order.splits, ALL_OOD];
	const names = [...new Set(ranks.ranks.map((r) => r.model))];
	const models = modelOrder(
		names.map((name) => ({ name })),
		meta
	);
	const series = models.map((model) => ({
		model,
		points: groups.flatMap((group) => {
			const r = ranks.ranks.find((x) => x.model === model && x.group === group);
			return r ? [{ group, rank: r.rank, lo: r.lo, hi: r.hi, p_rank: r.p_rank }] : [];
		})
	}));
	const tau = Object.fromEntries(
		ranks.tau.map((t) => [t.group, { estimate: t.estimate, lo: t.lo, hi: t.hi }])
	);
	return { groups, series, tau, nModels: models.length };
}

// ---------------------------------------------------------------------------------------------
// Explore (d): val vs test ranking agreement (Fig. 5)

/** Kendall τ_b between the models' val and test nMAE per (dataset, split), grouped by split in
 * display order, with the mean over datasets (Fig. 5; no CIs: val sets are not resampled). */
export function agreement(
	vt: Pick<ValTest, 'agreement'>,
	meta: Meta
): { split: string; mean: number | null; points: { dataset: string; tau: number }[] }[] {
	return meta.order.splits.map((split) => {
		const points = meta.order.datasets.flatMap((dataset) => {
			const r = vt.agreement.find((a) => a.dataset === dataset && a.split === split);
			return r && r.tau != null ? [{ dataset, tau: r.tau }] : [];
		});
		const mean = points.length ? points.reduce((s, p) => s + p.tau, 0) / points.length : null;
		return { split, mean, points };
	});
}

// ---------------------------------------------------------------------------------------------
// Explore (e): degradation vs split distance (Fig. 6)

/** The diagnostic of Fig. 6 (`views.DISTANCE`): Magpie k-NN distance to train, test / val. */
export const DISTANCE = 'test_val_ratio';

export interface DistanceCell {
	dataset: string;
	split: string;
	distance: number;
	value: number;
	lo: number;
	hi: number;
	n_models: number;
}

/** Aggregate (dataset, OOD split) cells with their distance ratio and degradation (geometric
 * mean over models, range over models), and Spearman ρ over them. */
export function distanceCells(diag: Pick<Diagnostics, 'cells' | 'spearman'>): {
	cells: DistanceCell[];
	rho: number;
} {
	const cells = diag.cells.flatMap((c) =>
		c.test_val_ratio == null
			? []
			: [
					{
						dataset: c.dataset,
						split: c.split,
						distance: c.test_val_ratio,
						value: c.value,
						lo: c.lo,
						hi: c.hi,
						n_models: c.n_models
					}
				]
	);
	return { cells, rho: diag.spearman[DISTANCE] ?? Number.NaN };
}

// ---------------------------------------------------------------------------------------------
// Shared

/** The note of a duplicate (dataset, split), e.g. "† perovskites pointgroup: same test set as
 * sgnum". */
export function duplicateNotes(meta: Meta): string[] {
	return meta.duplicates.map((d) => d.note);
}

/** Dataset rows by sample count (the Matbench landing order). */
export function bySize(datasets: Dataset[]): Dataset[] {
	return [...datasets].sort((a, b) => a.n - b.n);
}

// ---------------------------------------------------------------------------------------------
// Takeaways: one line per view (DESIGN.md §1), computed from the data so they follow the numbers.

const INPUT_NAME: Record<Input, string> = {
	composition: 'composition-only models',
	structure: 'structure models'
};

/** Overview: how far each input group's error grows on the element splits. */
export function profileTakeaway(lb: InputModels, meta: Meta): string {
	const parts = degradationRange(lb, meta, 'element')
		.sort((a, b) => b.hi - a.hi)
		.map((r) => `×${fmt(r.lo, 2)}–×${fmt(r.hi, 2)} for the ${INPUT_NAME[r.input]}`);
	if (!parts.length) return '';
	return `On the element splits the error of each model grows ${parts.join(', against ')}.`;
}

/** Explore (b): both input groups over all OOD cells, degradation and median R². */
export function inputTakeaway(rows: InputRow[]): string {
	const get = (input: Input, metric: string) =>
		rows.find((r) => r.model === input && r.metric === metric && r.group === ALL_OOD);
	const c = get('composition', 'degradation');
	const s = get('structure', 'degradation');
	const cr = get('composition', 'r2');
	const sr = get('structure', 'r2');
	if (!c || !s) return '';
	const ci = (r: InputRow, d: number) => `[${fmt(r.lo, d)}, ${fmt(r.hi, d)}]`;
	let out =
		`Over all OOD cells the error of composition-only models grows ×${fmt(c.estimate, 2)} ${ci(c, 2)},` +
		` that of structure models ×${fmt(s.estimate, 2)} ${ci(s, 2)}`;
	if (cr && sr) out += `, at a median R² of ${fmt(cr.estimate, 2)} vs ${fmt(sr.estimate, 2)}`;
	return `${out}.`;
}

/** Explore (c): where the random-split ranking agrees most and least with the OOD ranking. */
export function rankTakeaway(tau: Record<string, { estimate: number }>, splits: string[]): string {
	const rows = splits.flatMap((s) => (tau[s] ? [{ split: s, t: tau[s].estimate }] : []));
	if (!rows.length) return '';
	const lo = rows.reduce((a, b) => (b.t < a.t ? b : a));
	const hi = rows.reduce((a, b) => (b.t > a.t ? b : a));
	const all = tau[ALL_OOD];
	return (
		`The random-split ranking predicts the ${hi.split} ranking best (τ_b = ${fmt(hi.t, 2)}) and the` +
		` ${lo.split} ranking worst (τ_b = ${fmt(lo.t, 2)})` +
		(all ? `; against the headline ranking τ_b = ${fmt(all.estimate, 2)}.` : '.')
	);
}

/** Explore (d): mean val-vs-test τ_b on random against the lowest OOD split. */
export function agreementTakeaway(rows: ReturnType<typeof agreement>): string {
	const withMean = rows.filter((r) => r.mean != null) as { split: string; mean: number }[];
	const random = withMean.find((r) => r.split === 'random');
	const ood = withMean.filter((r) => r.split !== 'random');
	if (!random || !ood.length) return '';
	const lo = ood.reduce((a, b) => (b.mean < a.mean ? b : a));
	return (
		`Mean τ_b over tasks between the validation and the test ranking: ${fmt(random.mean, 2)} on random,` +
		` down to ${fmt(lo.mean, 2)} on ${lo.split}.`
	);
}

/** Explore (e): the sign and size of the rank correlation over the cells. */
export function distanceTakeaway(n: number, rho: number): string {
	if (!Number.isFinite(rho) || !n) return '';
	const trend = rho > 0 ? 'rises' : 'falls';
	return `Over ${n} (task, OOD split) cells the degradation ${trend} with the distance ratio (Spearman ρ = ${fmt(rho, 2)}).`;
}
