import { describe, expect, it } from 'vitest';

import { geomean } from './charts';
import {
	binGridsize,
	COMPARE_MAX,
	compareSeries,
	coverageText,
	DELTA_LIMIT,
	elementCells,
	fallbackText,
	fmtDuration,
	fmtParams,
	FULL_VIEW,
	heldOutGroups,
	hexagon,
	matbenchRatios,
	MIN_GRIDSIZE,
	MIN_VIEW_WIDTH,
	modelSplits,
	overfitSummary,
	pairDifferences,
	panView,
	parseSelection,
	plotPixels,
	splitModels,
	splitSizes,
	splitTasks,
	taskRanking,
	valTestRuns,
	zoomCorner,
	zoomOrigin,
	zoomView
} from './detail';
import {
	diagnostics,
	heldOut,
	leaderboard,
	loadElements,
	loadParity,
	matbench,
	meta,
	modelCards,
	overfit,
	valTest
} from './server/data';
import { isDuplicate, oodSplits } from './transforms';

const dup = meta.duplicates[0]!;
const models = meta.order.models;

describe('task pages', () => {
	it('ranks the models of a task by its OOD nMAE (by_dataset)', () => {
		for (const d of meta.order.datasets) {
			const rows = taskRanking(leaderboard, meta, d);
			expect(rows.map((r) => r.model).sort()).toEqual([...models].sort());
			const vals = rows.map((r) => r.ood_nmae!);
			expect(vals).toEqual([...vals].sort((a, b) => a - b));
			expect(rows.map((r) => r.place)).toEqual(rows.map((_, i) => i + 1));
			for (const r of rows) {
				const ref = leaderboard.by_dataset.find((x) => x.model === r.model && x.dataset === d)!;
				expect(r.ood_nmae).toBe(ref.ood_nmae);
				expect(r.input).toBe(leaderboard.models.find((m) => m.name === r.model)!.input);
			}
		}
	});

	it('gives missing scores no place', () => {
		const lb = {
			models: [
				{ ...leaderboard.models[0]!, name: 'A' },
				{ ...leaderboard.models[0]!, name: 'B' }
			],
			by_dataset: [
				{ ...leaderboard.by_dataset[0]!, model: 'A', dataset: 'x', ood_nmae: null },
				{ ...leaderboard.by_dataset[0]!, model: 'B', dataset: 'x', ood_nmae: 0.5 }
			]
		};
		expect(taskRanking(lb, meta, 'x').map((r) => [r.model, r.place])).toEqual([
			['B', 1],
			['A', null]
		]);
	});

	it('lists the split sizes of a task in split order (split_stats)', () => {
		const rows = splitSizes(diagnostics.split_stats, meta, 'jdft2d');
		expect(rows.map((r) => r.split)).toEqual(meta.order.splits);
		const ref = diagnostics.split_stats.find(
			(s) => s.dataset === 'jdft2d' && s.split === 'random'
		)!;
		expect(rows[0]).toMatchObject({ n_train: ref.n_train, n_test: ref.n_test });
		expect(rows[0]!.n_held_out_groups).toBeNull();
		const d = splitSizes(diagnostics.split_stats, meta, dup.dataset);
		expect(d.find((r) => r.split === dup.split)!.duplicate_of).toBe(dup.duplicate_of);
	});
});

describe('split pages', () => {
	it('joins the split diagnostics with the aggregate degradation cells', () => {
		const rows = splitTasks(diagnostics.split_stats, diagnostics.cells, meta, 'elements');
		expect(rows.map((r) => r.dataset)).toEqual(meta.order.datasets);
		for (const r of rows) {
			const c = diagnostics.cells.find((x) => x.dataset === r.dataset && x.split === 'elements')!;
			expect([r.degradation, r.distance]).toEqual([c.value, c.test_val_ratio]);
			expect(r.degradationRange).toEqual([c.lo, c.hi]);
		}
		const random = splitTasks(diagnostics.split_stats, diagnostics.cells, meta, 'random');
		expect(random.every((r) => r.degradation == null && r.stats.n_held_out_groups == null)).toBe(
			true
		);
		const d = splitTasks(diagnostics.split_stats, diagnostics.cells, meta, dup.split);
		const row = d.find((r) => r.dataset === dup.dataset)!;
		expect([row.duplicate_of, row.degradation]).toEqual([dup.duplicate_of, null]);
	});

	it('lists the held-out groups per task, none for random', () => {
		expect(heldOutGroups(heldOut, meta, 'random')).toEqual([]);
		const rows = heldOutGroups(heldOut, meta, 'chemsys');
		expect(rows.map((r) => r.dataset)).toEqual(meta.order.datasets);
	});

	it("takes each model's by_split value and CI on a split", () => {
		const pts = splitModels(
			leaderboard.by_split,
			leaderboard.models,
			meta,
			'ptgroups',
			'degradation'
		);
		expect(pts.map((p) => p.cat)).toEqual(models);
		for (const p of pts) {
			const r = leaderboard.by_split.find((b) => b.model === p.cat && b.split === 'ptgroups')!;
			expect([p.value, p.lo, p.hi]).toEqual([r.degradation, ...r.ci.degradation!]);
		}
		expect(
			splitModels(leaderboard.by_split, leaderboard.models, meta, 'random', 'degradation')
		).toEqual([]);
	});
});

describe('model pages', () => {
	const model = 'coGN';

	it('has a card for every model', () => {
		expect(modelCards.map((c) => c.name)).toEqual(models);
	});

	it('gives the per-split points of Fig. S3', () => {
		const deg = modelSplits(leaderboard.by_split, meta, model, 'degradation');
		expect(deg.map((p) => p.cat)).toEqual(oodSplits(meta));
		const r2 = modelSplits(leaderboard.by_split, meta, model, 'r2');
		expect(r2.map((p) => p.cat)).toEqual(meta.order.splits);
	});

	it('summarizes the overfit gap of Fig. S1 without the duplicate split', () => {
		const s = overfitSummary(overfit, meta, model);
		expect(s.runs.some((r) => isDuplicate(meta, r.dataset, r.split))).toBe(false);
		expect(s.runs).toEqual(
			overfit.filter((r) => r.model === model && !isDuplicate(meta, r.dataset, r.split))
		);
		const rnd = s.runs.filter((r) => r.split === 'random').map((r) => r.ratio);
		expect(s.random).toBeCloseTo(geomean(rnd), 12);
		expect(overfitSummary(overfit, meta, 'nobody')).toEqual({
			runs: [],
			random: null,
			ood: null,
			source: null
		});
	});

	it('divides our CI by the published Matbench MAE (Fig. S2 b)', () => {
		const pts = matbenchRatios(matbench, meta, model);
		expect(pts.map((p) => p.cat)).toEqual(meta.order.datasets);
		const r = matbench.find((x) => x.model === model && x.dataset === pts[0]!.cat)!;
		expect(pts[0]!.value).toBe(r.ratio);
		expect(pts[0]!.lo).toBeCloseTo((r.lo as number) / (r.published_mae as number), 12);
	});

	it('takes the val vs test runs of Fig. S6 with the per-split ratio', () => {
		const vt = valTestRuns(valTest, meta, model);
		expect(vt.runs.every((r) => r.model === model)).toBe(true);
		expect(Object.keys(vt.ratio)).toEqual(meta.order.splits);
		const xs = vt.runs.filter((r) => r.split === 'random').map((r) => r.ratio);
		expect(vt.ratio.random).toBeCloseTo(geomean(xs), 12);
	});

	it('formats parameters and training time', () => {
		expect(fmtParams(11987206)).toBe('11.99 M');
		expect(fmtParams(96641)).toBe('96.6 k');
		expect(fmtParams(512)).toBe('512');
		expect(fmtParams(null)).toBe('–');
		expect(fmtDuration(7200)).toBe('2.0 h');
		expect(fmtDuration(600)).toBe('10 min');
		expect(fmtDuration(10)).toBe('1 min');
		expect(fmtDuration(null)).toBe('–');
	});

	it('states the train-mean fallback on the card and in cell tooltips', () => {
		for (const card of modelCards) {
			const text = coverageText(card);
			if (card.fallback.n === 0) expect(text).toBe('every test material predicted');
			else {
				expect(text).toContain(card.fallback.n.toLocaleString('en-US'));
				expect(text).toContain(`Stated reason: ${card.missing}`);
			}
		}
		expect(modelCards.some((c) => c.fallback.n > 0)).toBe(true);
		expect(fallbackText(1, 0.99)).toContain('1 test material is predicted');
		expect(fallbackText(252, 0.98)).toContain('252 test materials are');
		expect(fallbackText(252, 0.98)).toContain('2.0 % of the test set');
	});
});

describe('element maps and parity', () => {
	it('places the map values on the periodic table (Fig. S8)', async () => {
		const mean = await loadElements('mean');
		const maps = mean.mp_e_form!;
		const held = maps.held_out?.elements ?? [];
		const cells = elementCells(meta, maps, 'elements', held);
		const fe = cells.find((c) => c.element === 'Fe')!;
		expect([fe.row, fe.col]).toEqual(meta.periodic.positions.Fe);
		expect(fe.value).toBe(maps.delta.elements!.Fe ?? null);
		expect(
			cells
				.filter((c) => c.outlined)
				.map((c) => c.element)
				.sort()
		).toEqual(held.filter((e) => cells.some((c) => c.element === e)).sort());
		// f-block rows only where present, shifted down
		for (const c of cells.filter((x) => x.row >= meta.periodic.f_row)) {
			expect(c.present).toBe(true);
			expect(c.row % 1).toBeCloseTo(meta.periodic.f_gap % 1);
		}
		const random = elementCells(meta, maps, 'random');
		expect(random.filter((c) => c.value != null).length).toBe(Object.keys(maps.random).length);
		expect(DELTA_LIMIT).toBe(2);
	});

	it('builds the hexagon of matplotlib hexbin (figS7_parity.hexagon)', () => {
		expect(hexagon(2, 3)).toEqual([
			[0, 1],
			[1, 0.5],
			[1, -0.5],
			[0, -1],
			[-1, -0.5],
			[-1, 0.5]
		]);
	});

	it('zooms the shared parity view about a fixed point and keeps it inside the extent', () => {
		const v = zoomView(FULL_VIEW, 0.5, 0.5, 0.5);
		expect(v).toEqual({ x: 0.25, y: 0.25, w: 0.5 });
		// the point under the cursor stays put
		const z = zoomView(v, 0.3, 0.6, 0.5);
		expect((0.3 - z.x) / z.w).toBeCloseTo((0.3 - v.x) / v.w);
		expect((0.6 - z.y) / z.w).toBeCloseTo((0.6 - v.y) / v.w);
		expect(zoomView(FULL_VIEW, 0.5, 0.5, 1e-6).w).toBe(MIN_VIEW_WIDTH);
		expect(zoomView(v, 0.9, 0.9, 10)).toEqual(FULL_VIEW);
		// zooming in at a corner, then out, never leaves [0, 1]
		expect(zoomView({ x: 0, y: 0, w: 0.2 }, 0, 0, 2)).toEqual({ x: 0, y: 0, w: 0.4 });
		expect(panView(v, 1, -1)).toEqual({ x: 0.5, y: 0, w: 0.5 });
		expect(panView(v, 0.1, 0.05)).toEqual({ x: 0.35, y: 0.3, w: 0.5 });
	});

	it('zooms the buttons with the smallest target, truncated toward zero, in the corner', () => {
		// extent of targets in [min, max] padded by 5 % of the range on each side
		const ext = (min: number, max: number) => [min - 0.05 * (max - min), max + 0.05 * (max - min)];
		const at = (min: number, max: number, v: number) => {
			const [lo, hi] = ext(min, max) as [number, number];
			return [zoomOrigin(lo, hi, 0.05), (v - lo) / (hi - lo)];
		};
		for (const [min, max, v] of [
			[0.0265, 1604, 0], // jdft2d
			[0, 2.7, 0],
			[-4.612, 2.5, -4], // mp_e_form
			[-0.64, 5.16, 0], // perovskites
			[59.59, 3643, 59], // phonons
			[59, 3643, 59] // an integer minimum stays put
		] as const) {
			const [got, want] = at(min, max, v);
			expect(got, `${min}`).toBeCloseTo(want!, 12);
		}
		const v = zoomCorner(FULL_VIEW, 0.1, 0.5);
		expect(v).toEqual({ x: 0.1, y: 0.1, w: 0.5 });
		expect(zoomCorner(v, 0.1, 1 / 1.5).x).toBe(0.1);
		expect(zoomCorner({ x: 0.1, y: 0.1, w: 0.8 }, 0.1, 1.5)).toEqual(FULL_VIEW);
		expect(zoomCorner({ x: 0.5, y: 0.2, w: 0.25 }, 0.1, 0.5)).toEqual({ x: 0.1, y: 0.1, w: 0.125 });
	});

	it('pins the smallest target of every task, truncated toward zero, on the exported extents', async () => {
		const parity = await loadParity(leaderboard.models[0]!.name);
		const want: Record<string, number> = {
			jdft2d: 0,
			log_gvrh: 0,
			log_kvrh: 0,
			mp_e_form: -4,
			mp_gap: 0,
			perovskites: 0,
			phonons: 59
		};
		for (const [d, splits] of Object.entries(parity)) {
			const { lo, hi, pad } = Object.values(splits)[0]!;
			expect(lo + zoomOrigin(lo, hi, pad) * (hi - lo), d).toBeCloseTo(want[d]!, 9);
		}
		expect(Object.keys(parity).sort()).toEqual(Object.keys(want).sort());
	});

	it('picks the gridsize for ~10 px hexagons, doubling it per halving of the view', () => {
		// a 130 px plot unzoomed: ~13 hexagons of 10 px -> 14; zooming 2x doubles it
		expect(binGridsize(130, 1)).toBe(14);
		expect(binGridsize(130, 0.5)).toBe(28);
		expect(binGridsize(536, 1)).toBe(57);
		expect(binGridsize(536, 1, 20)).toBe(28);
		expect(binGridsize(20, 1)).toBe(MIN_GRIDSIZE);
		expect(plotPixels(242)).toBeCloseTo(200);
		expect(plotPixels(542, true)).toBeCloseTo(480);
	});
});

describe('compare', () => {
	it('gives one dot series per selected model', () => {
		const out = compareSeries(leaderboard.by_split, meta, ['coGN', 'CrabNet'], 'degradation');
		expect(out.cats).toEqual(oodSplits(meta));
		expect(out.series.map((s) => [s.name, s.color])).toEqual([
			['coGN', meta.colors.models.coGN],
			['CrabNet', meta.colors.models.CrabNet]
		]);
	});

	it('orients the paired differences as given, flipping stored rows', () => {
		const [a, b] = [models[0]!, models[1]!];
		const stored = leaderboard.differences.find((d) => d.model === a && d.vs === b)!;
		const [same] = pairDifferences(leaderboard.differences, [a, b]);
		expect(same).toEqual(stored);
		const [flip] = pairDifferences(leaderboard.differences, [b, a]);
		expect(flip!.estimate).toBe(-stored.estimate);
		expect(flip!.ci).toEqual([-stored.ci[1]!, -stored.ci[0]!]);
		expect(flip!.p).toBeCloseTo(1 - stored.p, 12);
		expect(pairDifferences(leaderboard.differences, models.slice(0, 4))).toHaveLength(6);
	});

	it('parses the selection from the URL', () => {
		const fallback = ['coGN', 'coNGN'];
		expect(parseSelection('CrabNet,coGN', models, fallback)).toEqual(
			models.filter((m) => m === 'CrabNet' || m === 'coGN')
		);
		expect(parseSelection('coGN', models, fallback)).toEqual(fallback);
		expect(parseSelection('x,y', models, fallback)).toEqual(fallback);
		expect(parseSelection(null, models, fallback)).toEqual(fallback);
		expect(parseSelection(models.join(','), models, fallback)).toHaveLength(COMPARE_MAX);
	});
});
