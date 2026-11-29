import { describe, expect, it } from 'vitest';

import {
	agreement,
	agreementTakeaway,
	ALL_OOD,
	bestCounts,
	cellLabel,
	darkTextOn,
	degradationRange,
	deoverlap,
	distanceCells,
	distanceTakeaway,
	dodge,
	geomean,
	groupSpans,
	heatmap,
	inputComparison,
	inputRatio,
	inputTakeaway,
	logTicks,
	markerPath,
	MEAN,
	profile,
	profileTakeaway,
	rankChanges,
	rankTakeaway,
	sig
} from './charts';
import { diagnostics, inputGroups, leaderboard, meta, ranks, valTest } from './server/data';
import { oodSplits } from './transforms';

describe('geometry and formats', () => {
	it('spreads dodge offsets evenly around 0 (style.dodge)', () => {
		expect(dodge(1)).toEqual([0]);
		expect(dodge(2, 0.5)).toEqual([-0.125, 0.125]);
		expect(dodge(7, 0.6).reduce((a, b) => a + b, 0)).toBeCloseTo(0);
	});

	it('pushes labels apart, keeps their order and the bounds', () => {
		const out = deoverlap([10, 12, 11, 50], 14, 0, 100);
		const sorted = [...out].sort((a, b) => a - b);
		for (let i = 1; i < sorted.length; i++)
			expect(sorted[i]! - sorted[i - 1]!).toBeGreaterThanOrEqual(14 - 1e-6);
		expect(out[0]! < out[2]! && out[2]! < out[1]!).toBe(true);
		expect(Math.min(...out)).toBeGreaterThanOrEqual(0);
		expect(deoverlap([100, 100], 14, 0, 100).every((y) => y <= 100)).toBe(true);
		expect(deoverlap([5, 50], 14)).toEqual([5, 50]);
	});

	it('draws every dataset marker as a closed path', () => {
		for (const m of [...Object.values(meta.markers), 'unknown'])
			expect(markerPath(m, 4)).toMatch(/^M.*Z$/);
		expect(markerPath('s', 1)).toBe('M-0.85,-0.85L0.85,-0.85L0.85,0.85L-0.85,0.85Z');
	});

	it('writes two significant digits as Fig. 2', () => {
		expect(sig(0.893)).toBe('0.89');
		expect(sig(0.0312)).toBe('0.031');
		expect(sig(1.2)).toBe('1.2');
		expect(sig(0.9)).toBe('0.90');
		expect(sig(123.4)).toBe('123');
		expect(sig(-0.25)).toBe('−0.25');
		expect(sig(null)).toBe('–');
		expect(cellLabel('r2', -0.0585)).toBe('−0.06');
		expect(cellLabel('mae', 59.518)).toBe('59.5');
	});

	it('picks log colour-bar ticks as fig2_heatmaps.colorbar_ticks', () => {
		expect(logTicks(0.18, 0.91)).toEqual([0.2, 0.3, 0.5]);
		expect(logTicks(0.011, 2.5)).toEqual([0.02, 0.1, 0.5]);
		expect(logTicks(0.41, 0.48)).toEqual([0.41, 0.48]);
	});

	it('chooses the cell text colour by luminance', () => {
		expect(darkTextOn('#FFFFFF')).toBe(true);
		expect(darkTextOn('#000000')).toBe(false);
		expect(darkTextOn('rgb(254, 232, 56)')).toBe(true);
		expect(darkTextOn('rgb(0, 34, 78)')).toBe(false);
	});

	it('takes geometric means', () => {
		expect(geomean([1, 4])).toBeCloseTo(2);
		expect(geomean([])).toBeNaN();
	});
});

describe('Overview profile', () => {
	it('has every model on the OOD splits (degradation) and random first (nMAE)', () => {
		const d = profile(leaderboard, meta, 'degradation');
		expect(d.splits).toEqual(oodSplits(meta));
		expect(d.series.map((s) => s.model)).toEqual(meta.order.models);
		const n = profile(leaderboard, meta, 'nmae');
		expect(n.splits[0]).toBe('random');
		for (const s of d.series) expect(s.points).toHaveLength(d.splits.length);
		for (const s of n.series) expect(s.points).toHaveLength(n.splits.length);
	});

	it('shows the by_split values with their CIs', () => {
		const d = profile(leaderboard, meta, 'degradation');
		for (const s of d.series)
			for (const p of s.points) {
				const r = leaderboard.by_split.find((b) => b.model === s.model && b.split === p.split)!;
				expect(p.value).toBe(r.degradation);
				expect(p.ci).toEqual(r.ci.degradation);
			}
	});

	it('agrees with the split difficulty of meta (geometric mean over models)', () => {
		const d = profile(leaderboard, meta, 'degradation');
		for (const s of meta.splits.filter((x) => x.difficulty != null)) {
			const vals = d.series.map((x) => x.points.find((p) => p.split === s.name)!.value);
			expect(geomean(vals)).toBeCloseTo(s.difficulty!, 10);
		}
	});

	it('brackets contiguous split groups', () => {
		const spans = groupSpans(meta, oodSplits(meta));
		expect(spans.map((s) => s.label)).toEqual(['easy', 'structural', 'element']);
		expect(spans[0]).toEqual({ label: 'easy', from: 0, to: 1 });
		expect(spans.at(-1)!.to).toBe(oodSplits(meta).length - 1);
		expect(groupSpans(meta, meta.order.splits)[0]!.label).toBe('in distribution');
	});

	it('states the element-split range per input group', () => {
		const ranges = degradationRange(leaderboard, meta, 'element');
		expect(ranges.map((r) => r.input).sort()).toEqual(['composition', 'structure']);
		for (const r of ranges) expect(r.lo).toBeLessThanOrEqual(r.hi);
		const text = profileTakeaway(leaderboard, meta);
		for (const r of ranges) expect(text).toContain(`×${r.hi.toFixed(2)}`);
	});
});

describe('Explore heatmap (Fig. 2)', () => {
	const data = {
		models: leaderboard.models,
		by_split: leaderboard.by_split,
		results: leaderboard.results
	};

	it('shows the per-run test metric with its CI', () => {
		const hm = heatmap(data, meta, 'jdft2d', 'mae');
		expect(hm.models).toEqual(meta.order.models);
		expect(hm.splits).toEqual(meta.order.splits);
		for (const row of hm.rows)
			for (const c of row) {
				const r = leaderboard.results.find(
					(x) => x.dataset === 'jdft2d' && x.split === c.split && x.model === c.model
				)!;
				expect(c.value).toBe(r.test.mae);
				expect(c.ci).toEqual(r.test_ci.mae);
				expect(c.fallback).toEqual({ n: r.n_fallback, coverage: r.coverage });
			}
		const mean = heatmap(data, meta, MEAN, 'nmae');
		expect(mean.rows.flat().every((c) => c.fallback === null)).toBe(true);
	});

	it('marks the best cell per split, never on the duplicate split', () => {
		const hm = heatmap(data, meta, 'perovskites', 'nmae');
		const j = hm.splits.indexOf('pointgroup');
		expect(hm.rows.every((r) => r[j]!.duplicate && !r[j]!.best)).toBe(true);
		hm.splits.forEach((s, k) => {
			if (k === j) return;
			const col = hm.rows.map((r) => r[k]!);
			const best = col.filter((c) => c.best);
			expect(best).toHaveLength(1);
			expect(best[0]!.value).toBe(Math.min(...col.map((c) => c.value!)));
		});
		const r2 = heatmap(data, meta, 'perovskites', 'r2');
		const col = r2.rows.map((r) => r[0]!);
		expect(col.find((c) => c.best)!.value).toBe(Math.max(...col.map((c) => c.value!)));
	});

	it('flags the cells worse than the dummy and the few-group splits, on task panels only', () => {
		const hm = heatmap(data, meta, 'jdft2d', 'nmae');
		for (const row of hm.rows)
			for (const c of row) {
				const r = leaderboard.results.find(
					(x) => x.dataset === 'jdft2d' && x.split === c.split && x.model === c.model
				)!;
				expect(c.worse).toBe(r.test.mae > r.test.dummy_mae!);
				const few = meta.few_groups.find((f) => f.dataset === 'jdft2d' && f.split === c.split);
				expect(c.fewGroups).toBe(few?.n_groups);
			}
		expect(hm.rows.flat().some((c) => c.worse)).toBe(true);
		expect(hm.rows[0]![hm.splits.indexOf('crystalsys')]!.fewGroups).toBe(1);
		const mean = heatmap(data, meta, MEAN, 'nmae');
		expect(mean.rows.flat().every((c) => !c.worse && c.fewGroups === undefined)).toBe(true);
	});

	it('leaves the duplicate split out of the colour domain', () => {
		const hm = heatmap(data, meta, 'perovskites', 'nmae');
		const vals = hm.rows
			.flat()
			.filter((c) => !c.duplicate)
			.map((c) => c.value!);
		expect(hm.domain).toEqual([Math.min(...vals), Math.max(...vals)]);
		expect(hm.log).toBe(true);
		expect(heatmap(data, meta, 'jdft2d', 'r2').domain[0]).toBeGreaterThanOrEqual(0);
	});

	it('takes the mean panel from by_split, without MAE and RMSE', () => {
		const hm = heatmap(data, meta, MEAN, 'nmae');
		for (const row of hm.rows)
			for (const c of row)
				expect(c.value).toBe(
					leaderboard.by_split.find((b) => b.model === c.model && b.split === c.split)!.nmae
				);
		expect(
			heatmap(data, meta, MEAN, 'mae')
				.rows.flat()
				.every((c) => c.value == null)
		).toBe(true);
		expect(hm.rows.flat().some((c) => c.duplicate)).toBe(false);
		expect(heatmap(data, meta, MEAN, 'mae').domain.every(Number.isFinite)).toBe(true);
		const counts = bestCounts(hm);
		expect(counts.reduce((s, c) => s + c.n, 0)).toBe(hm.splits.length);
	});
});

describe('Explore input groups (Fig. 3)', () => {
	it('pools both groups over every OOD split and all OOD', () => {
		for (const metric of ['degradation', 'r2'] as const) {
			const d = inputComparison(inputGroups, leaderboard, meta, metric);
			expect(d.groups).toEqual([...oodSplits(meta), ALL_OOD]);
			for (const s of d.series) {
				expect(s.points.map((p) => p.group)).toEqual(d.groups);
				for (const p of s.points) expect(p.lo <= p.estimate && p.estimate <= p.hi).toBe(true);
				const members = leaderboard.models.filter((m) => m.input === s.input).map((m) => m.name);
				expect([...s.members].sort()).toEqual([...members].sort());
				expect(s.models).toHaveLength(members.length * oodSplits(meta).length);
			}
		}
	});

	it('gives the paired ratio and the takeaway', () => {
		expect(inputRatio(inputGroups, ALL_OOD)?.model).toBe('composition/structure');
		const c = inputGroups.find(
			(r) => r.model === 'composition' && r.metric === 'degradation' && r.group === ALL_OOD
		)!;
		expect(inputTakeaway(inputGroups)).toContain(`×${c.estimate.toFixed(2)}`);
		expect(inputTakeaway([])).toBe('');
	});
});

describe('Explore rank changes (Fig. 4)', () => {
	it('has a rank per model and group, headline ranks equal to the leaderboard', () => {
		const d = rankChanges(ranks, meta);
		expect(d.groups).toEqual([...meta.order.splits, ALL_OOD]);
		expect(d.nModels).toBe(leaderboard.models.length);
		for (const s of d.series) {
			expect(s.points.map((p) => p.group)).toEqual(d.groups);
			const m = leaderboard.models.find((x) => x.name === s.model)!;
			const head = s.points.at(-1)!;
			expect(head.rank).toBe(m.rank);
			expect([head.lo, head.hi]).toEqual(m.rank_ci);
			for (const p of s.points) {
				const b = leaderboard.by_split.find((x) => x.model === s.model && x.split === p.group);
				if (b) expect(p.rank).toBe(b.rank);
			}
		}
		for (const s of oodSplits(meta)) expect(d.tau[s]).toBeDefined();
	});

	it('names the best and worst agreeing split', () => {
		const tau = { a: { estimate: 0.9 }, b: { estimate: 0.2 }, [ALL_OOD]: { estimate: 0.5 } };
		expect(rankTakeaway(tau, ['a', 'b'])).toBe(
			'The random-split ranking predicts the a ranking best (τ_b = 0.90) and the b ranking worst (τ_b = 0.20); against the headline ranking τ_b = 0.50.'
		);
		expect(rankTakeaway({}, ['a'])).toBe('');
	});
});

describe('Explore val vs test (Fig. 5) and distance (Fig. 6)', () => {
	it('groups the val-vs-test τ_b by split with the mean over tasks', () => {
		const rows = agreement(valTest, meta);
		expect(rows.map((r) => r.split)).toEqual(meta.order.splits);
		const n = rows.reduce((s, r) => s + r.points.length, 0);
		expect(n).toBe(valTest.agreement.filter((a) => a.tau != null).length);
		for (const r of rows)
			if (r.points.length)
				expect(r.mean).toBeCloseTo(r.points.reduce((s, p) => s + p.tau, 0) / r.points.length);
		expect(agreementTakeaway(rows)).toMatch(/on random, down to .* on \w+\.$/);
	});

	it('takes every diagnostic cell with a distance ratio', () => {
		const d = distanceCells(diagnostics);
		expect(d.cells).toHaveLength(diagnostics.cells.filter((c) => c.test_val_ratio != null).length);
		expect(d.rho).toBe(diagnostics.spearman.test_val_ratio);
		for (const c of d.cells) expect(c.lo <= c.value && c.value <= c.hi).toBe(true);
		expect(distanceTakeaway(48, 0.59)).toContain('rises');
		expect(distanceTakeaway(48, -0.3)).toContain('falls');
		expect(distanceTakeaway(0, Number.NaN)).toBe('');
	});
});
