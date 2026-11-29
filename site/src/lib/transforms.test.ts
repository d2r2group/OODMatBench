import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { diagnostics, leaderboard, loadParity, meta, ranks, valTest } from './server/data';
import {
	bestPerDataset,
	byRank,
	colorOf,
	facts,
	fewGroups,
	fewGroupsText,
	fmt,
	fmtCi,
	fmtRatio,
	hexBins,
	hexSteps,
	isDuplicate,
	matbenchTaskUrl,
	oodSplits,
	rankLabel,
	ratioTicks,
	unitLabel
} from './transforms';
import type { Leaderboard, ParityPointsIndex } from './types';

describe('number formats', () => {
	it('formats values, CIs and ratios', () => {
		expect(fmt(0.27334)).toBe('0.273');
		expect(fmt(-1.5, 1)).toBe('−1.5');
		expect(fmt(-0.0001)).toBe('0.000');
		expect(fmt(null)).toBe('–');
		expect(fmt(Number.NaN)).toBe('–');
		expect(fmtCi(0.2733, [0.2494, 0.2998])).toBe('0.273 [0.249, 0.300]');
		expect(fmtCi(0.2733, [null, null])).toBe('0.273');
		expect(fmtRatio(1.5621)).toBe('×1.56');
		expect(fmtRatio(null)).toBe('–');
	});

	it('labels ranks and their intervals', () => {
		expect(rankLabel(2, [2, 2])).toBe('2');
		expect(rankLabel(6, [5, 7])).toBe('5–7');
		expect(rankLabel(3, undefined)).toBe('3');
	});

	it('keeps the ratio ticks within the padded range', () => {
		expect(ratioTicks([0.5, 1, 1.5, 2, 3, 4], 0.95, 3.46)).toEqual([1, 1.5, 2, 3]);
		expect(ratioTicks(meta.ratio_ticks, 1, 1)).toEqual([1]);
	});

	it('writes units', () => {
		expect(unitLabel('cm^-1')).toBe('cm⁻¹');
		expect(unitLabel('eV/atom')).toBe('eV/atom');
	});
});

describe('the exported data', () => {
	it('agrees between meta and the leaderboard', () => {
		expect([...meta.order.models].sort()).toEqual(leaderboard.models.map((m) => m.name).sort());
		expect([...meta.order.splits].sort()).toEqual(leaderboard.splits.map((s) => s.name).sort());
		expect(meta.order.splits[0]).toBe('random');
		expect(meta.splits.map((s) => s.name)).toEqual(meta.order.splits);
		for (const m of meta.order.models)
			expect(colorOf(meta.colors.models, m)).toMatch(/^#[0-9A-F]{6}$/);
		expect(colorOf(meta.colors.models, 'Unknown')).toBe('#888888');
		expect(oodSplits(meta)).not.toContain('random');
		expect(isDuplicate(meta, 'perovskites', 'pointgroup')).toBe(true);
		expect(isDuplicate(meta, 'perovskites', 'sgnum')).toBe(false);
	});

	it('orders the OOD splits by mean degradation', () => {
		const difficulty = meta.splits.slice(1).map((s) => s.difficulty ?? Number.NaN);
		expect(difficulty).toEqual([...difficulty].sort((a, b) => a - b));
	});

	it('counts the headline facts', () => {
		expect(facts(leaderboard)).toEqual({
			models: meta.order.models.length,
			datasets: meta.order.datasets.length,
			oodSplits: oodSplits(meta).length
		});
	});

	it('ranks models by the headline', () => {
		const ranked = byRank(leaderboard, meta.order.models);
		expect(ranked.map((m) => m.rank)).toEqual([...ranked.map((m) => m.rank)].sort((a, b) => a - b));
		const ood = ranked.map((m) => m.ood_nmae);
		expect(ood).toEqual([...ood].sort((a, b) => a - b));
		const headline = ranks.ranks.filter((r) => r.group === 'all OOD');
		for (const m of leaderboard.models) {
			expect(headline.find((r) => r.model === m.name)?.rank).toBe(m.rank);
		}
	});

	it('ranks external-data models after the others, among themselves', () => {
		const [a, b] = leaderboard.models;
		if (!a || !b) throw new Error('need two models');
		const lb = {
			...leaderboard,
			models: [
				{ ...a, external_data: true, rank: 1 },
				{ ...b, rank: 1 }
			]
		};
		expect(byRank(lb, meta.order.models).map((m) => m.name)).toEqual([b.name, a.name]);
	});

	it('finds the best OOD model per task', () => {
		const best = bestPerDataset(leaderboard, meta.order.models);
		expect(Object.keys(best).sort()).toEqual(leaderboard.datasets.map((d) => d.name).sort());
		for (const [dataset, b] of Object.entries(best)) {
			const rows = leaderboard.by_dataset.filter((r) => r.dataset === dataset);
			expect(b.ood_nmae).toBe(Math.min(...rows.map((r) => r.ood_nmae ?? Infinity)));
		}
	});

	it('leaves the duplicate split out of the model-free tables', () => {
		const dup = (r: { dataset: string; split: string }) => isDuplicate(meta, r.dataset, r.split);
		expect(diagnostics.cells.some(dup)).toBe(false);
		expect(valTest.runs.some(dup)).toBe(false);
	});
});

describe('small cases', () => {
	it('finds the few-group cells and words their badge', () => {
		expect(fewGroups(meta, 'jdft2d', 'crystalsys')).toBe(1);
		expect(fewGroups(meta, 'perovskites', 'ptgroups')).toBe(2);
		expect(fewGroups(meta, 'jdft2d', 'elements')).toBeUndefined();
		expect(meta.few_groups.every((c) => c.n_groups <= meta.few_groups_max)).toBe(true);
		expect(fewGroupsText(1)).toBe('1 held-out group: the CI covers material sampling only');
		expect(fewGroupsText(2)).toBe('2 held-out groups: the CI covers material sampling only');
	});
	it('links a task to its Matbench v0.1 leaderboard page', () => {
		expect(matbenchTaskUrl('matbench_jdft2d')).toBe(
			'https://matbench.materialsproject.org/Leaderboards%20Per-Task/matbench_v0.1_matbench_jdft2d/'
		);
	});
	it('breaks ties in the best model by display order', () => {
		const lb = {
			by_dataset: [
				{ model: 'B', dataset: 'd', ood_nmae: 0.5 },
				{ model: 'A', dataset: 'd', ood_nmae: 0.5 },
				{ model: 'C', dataset: 'd', ood_nmae: null }
			]
		} as unknown as Leaderboard;
		expect(bestPerDataset(lb, ['A', 'B', 'C'])).toEqual({ d: { model: 'A', ood_nmae: 0.5 } });
	});

	it('bins points like numpy, rounding halves to even', () => {
		expect(hexSteps(0, 40, 40)).toEqual([1, 40 / 23]);
		// u = 2.5 rounds to 2 (main lattice col 4); points outside the extent are left out
		expect(hexBins([2.5, 2.5, 50], [0, 0, 0], 0, 40, 40)).toEqual([[4, 0, 2]]);
		expect(hexBins([0.5], [20 / 23], 0, 40, 40)).toEqual([[1, 1, 1]]);
	});

	it('rebins the exported raw points into the exported hexbins', async () => {
		const dir = 'static/parity-points';
		const index = JSON.parse(readFileSync(`${dir}/index.json`, 'utf8')) as ParityPointsIndex;
		const f32 = (path: string) =>
			new Float32Array(new Uint8Array(readFileSync(`${dir}/${path}`)).buffer);
		let panels = 0;
		for (const { name: model } of leaderboard.models) {
			for (const [dataset, splits] of Object.entries(await loadParity(model))) {
				const t = f32(`${dataset}/true.f32`);
				const p = f32(`${dataset}/${model}.f32`);
				for (const [split, panel] of Object.entries(splits)) {
					const [o, n] = index[dataset]![split]!;
					expect(n).toBe(panel.n_test);
					const pts = [t.subarray(o, o + n), p.subarray(o, o + n)] as const;
					expect(
						hexBins(...pts, panel.lo, panel.hi, panel.gridsize),
						`${model} ${dataset}/${split}`
					).toEqual(panel.bins);
					panels++;
				}
			}
		}
		expect(panels).toBe(
			leaderboard.models.length * meta.order.datasets.length * meta.order.splits.length
		);
	});
});
