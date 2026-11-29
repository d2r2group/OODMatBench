// Pure data transforms and number formats shared by the pages (site/DESIGN.md §7). They take the
// data as arguments so vitest can check them on both the real export and small cases.

import type { Ci, Leaderboard, Meta } from './types';

const MINUS = '−';
export const DASH = '–';

/** `v` with `digits` decimals and a true minus sign; an en dash for missing values. */
export function fmt(v: number | null | undefined, digits = 3): string {
	if (v == null || !Number.isFinite(v)) return DASH;
	const s = v.toFixed(digits);
	return s.startsWith('-') && Number(s) !== 0 ? MINUS + s.slice(1) : s.replace(/^-/, '');
}

/** Value with its 95 % CI: `0.273 [0.249, 0.300]`. */
export function fmtCi(v: number | null | undefined, ci: Ci | undefined, digits = 3): string {
	const value = fmt(v, digits);
	if (!ci || ci[0] == null || ci[1] == null) return value;
	return `${value} [${fmt(ci[0], digits)}, ${fmt(ci[1], digits)}]`;
}

/** A ratio such as the degradation: `×1.56`. */
export function fmtRatio(v: number | null | undefined, digits = 2): string {
	return v == null || !Number.isFinite(v) ? DASH : `×${fmt(v, digits)}`;
}

/** A rank, or its interval when the 95 % rank interval spans more than one place: `5–7`. */
export function rankLabel(rank: number, rankCi: [number, number] | undefined): string {
	if (!rankCi || rankCi[0] === rankCi[1]) return String(rank);
	return `${rankCi[0]}${DASH}${rankCi[1]}`;
}

/** The ratio-axis ticks (`meta.ratio_ticks`) inside [lo, hi] padded by 8 %, as the figures. */
export function ratioTicks(ticks: number[], lo: number, hi: number): number[] {
	return ticks.filter((t) => lo / 1.08 <= t && t <= hi * 1.08);
}

/** Colour of a model, split or input; mid grey for a name without one. */
export function colorOf(colors: Record<string, string>, name: string): string {
	return colors[name] ?? '#888888';
}

/** The OOD splits of `meta.order.splits` (every split but `random`), in display order. */
export function oodSplits(meta: Meta): string[] {
	return meta.order.splits.filter((s) => s !== 'random');
}

/** Whether (dataset, split) duplicates another split's test set (never in an aggregate). */
export function isDuplicate(meta: Meta, dataset: string, split: string): boolean {
	return meta.duplicates.some((d) => d.dataset === dataset && d.split === split);
}

/** The headline facts of the landing page: numbers of models, tasks and OOD split types. */
export function facts(lb: Leaderboard): { models: number; datasets: number; oodSplits: number } {
	return {
		models: lb.models.length,
		datasets: lb.datasets.length,
		oodSplits: lb.splits.filter((s) => s.ood).length
	};
}

/** Models by headline rank (ties in display order `order`); models using external training data,
 * ranked among themselves, after the others. */
export function byRank(lb: Leaderboard, order: string[]): Leaderboard['models'] {
	const pos = (name: string) => {
		const i = order.indexOf(name);
		return i < 0 ? order.length : i;
	};
	return [...lb.models].sort(
		(a, b) =>
			Number(a.external_data) - Number(b.external_data) ||
			a.rank - b.rank ||
			pos(a.name) - pos(b.name)
	);
}

/** Per dataset, the model with the lowest OOD nMAE (point estimate; ties: display order). */
export function bestPerDataset(
	lb: Leaderboard,
	order: string[]
): Record<string, { model: string; ood_nmae: number }> {
	const out: Record<string, { model: string; ood_nmae: number }> = {};
	for (const model of order) {
		for (const r of lb.by_dataset) {
			if (r.model !== model || r.ood_nmae == null) continue;
			const best = out[r.dataset];
			if (!best || r.ood_nmae < best.ood_nmae) out[r.dataset] = { model, ood_nmae: r.ood_nmae };
		}
	}
	return out;
}

/** Lattice steps (sx, sy) of `gridsize` hexagons across [lo, hi] (`permaterial.hex_steps`). */
export function hexSteps(lo: number, hi: number, gridsize: number): [number, number] {
	return [(hi - lo) / gridsize, (hi - lo) / Math.floor(gridsize / Math.sqrt(3))];
}

/** Round half to even, as numpy's `round`. */
const rint = (x: number) => (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x));

/** Nonzero hexbins [col, row, count] of the points (t[i], p[i]) inside [lo, hi]², sorted by
 * (col, row): `oodmatbench.permaterial.hex_bins` (matplotlib's `hexbin` lattice). */
export function hexBins(
	t: ArrayLike<number>,
	p: ArrayLike<number>,
	lo: number,
	hi: number,
	gridsize: number
): [number, number, number][] {
	const [sx, sy] = hexSteps(lo, hi, gridsize);
	const counts = new Map<number, number>();
	for (let i = 0; i < t.length; i++) {
		const x = t[i]!;
		const y = p[i]!;
		if (!(x >= lo && x <= hi && y >= lo && y <= hi)) continue;
		const u = (x - lo) / sx;
		const v = (y - lo) / sy;
		const i1 = rint(u);
		const j1 = rint(v);
		const i2 = Math.floor(u);
		const j2 = Math.floor(v);
		const d1 = (u - i1) ** 2 + 3 * (v - j1) ** 2;
		const d2 = (u - i2 - 0.5) ** 2 + 3 * (v - j2 - 0.5) ** 2;
		const key = d1 < d2 ? 2 * i1 * 65536 + 2 * j1 : (2 * i2 + 1) * 65536 + 2 * j2 + 1;
		counts.set(key, (counts.get(key) ?? 0) + 1);
	}
	return [...counts.keys()]
		.sort((a, b) => a - b)
		.map((k) => [Math.floor(k / 65536), k % 65536, counts.get(k)!]);
}

/** A dataset unit for labels: `cm^-1` -> `cm⁻¹`. */
export function unitLabel(unit: string): string {
	return unit.replace('^-1', '⁻¹');
}

/** A ratio with its 95 % CI: `×1.56 [1.42, 1.70]`. */
export function fmtRatioCi(v: number | null | undefined, ci: Ci | undefined, digits = 2): string {
	const value = fmtRatio(v, digits);
	if (!ci || ci[0] == null || ci[1] == null || value === DASH) return value;
	return `${value} [${fmt(ci[0], digits)}, ${fmt(ci[1], digits)}]`;
}

/** The task's page on the Matbench v0.1 per-task leaderboard (`matbench_name`: e.g. `matbench_jdft2d`). */
export const matbenchTaskUrl = (matbenchName: string): string =>
	`https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_${matbenchName}/`;

/** The one sentence on what the bootstrap CIs cover, used on every page (and in the paper and
 * README). */
export const CI_SCOPE =
	'The 95 % bootstrap CIs cover test sampling only, not training noise, the choice of held-out groups, or overlap between test sets.';

/** Mark of a cell with at most `meta.few_groups_max` held-out groups. */
export const FEW_GROUPS_MARK = '‡';

/** Held-out groups of (dataset, split) if it is a few-group cell (`meta.few_groups`). */
export function fewGroups(meta: Meta, dataset: string, split: string): number | undefined {
	return meta.few_groups.find((c) => c.dataset === dataset && c.split === split)?.n_groups;
}

/** The badge text of a few-group cell. */
export function fewGroupsText(n: number): string {
	return `${n} held-out group${n === 1 ? '' : 's'}: the CI covers material sampling only`;
}
