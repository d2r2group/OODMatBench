<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3-scale';

	import { distanceCells, distanceTakeaway, markerPath, type DistanceCell } from '$lib/charts';
	import { colorOf, fmt, fmtRatio, oodSplits, ratioTicks } from '$lib/transforms';
	import type { Diagnostics, Meta } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import SplitDatasetLegend from '../SplitDatasetLegend.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Explore (e), Fig. 6: degradation of every aggregate (task, OOD split) cell (geometric mean
	// over models, bar = range over models) against the Magpie k-NN distance of its test set to
	// train, test / val; colour = split, marker = task, Spearman ρ without p-value.
	let { diagnostics, meta }: { diagnostics: Pick<Diagnostics, 'cells' | 'spearman'>; meta: Meta } =
		$props();

	let width = $state(720);
	let dataset = $state<string>('all');
	let tip = $state<{ x: number; y: number; c: DistanceCell } | null>(null);

	const data = $derived(distanceCells(diagnostics));
	const splits = $derived(oodSplits(meta).filter((s) => data.cells.some((c) => c.split === s)));
	const datasets = $derived(
		meta.order.datasets.filter((d) => data.cells.some((c) => c.dataset === d))
	);
	const W = $derived(Math.max(300, width));
	const H = $derived(W < 560 ? 320 : 360);
	const m = { l: 50, r: 12, t: 12, b: 44 };
	const x = $derived.by(() => {
		const xs = data.cells.map((c) => c.distance);
		const lo = Math.min(...xs);
		const hi = Math.max(...xs);
		const pad = (hi - lo) * 0.05;
		return scaleLinear()
			.domain([lo - pad, hi + pad])
			.range([m.l, W - m.r])
			.nice();
	});
	const y = $derived(
		scaleLog()
			.domain([
				Math.min(...data.cells.map((c) => c.lo)) / 1.08,
				Math.max(...data.cells.map((c) => c.hi)) * 1.08
			])
			.range([H - m.b, m.t])
	);
	const yTicks = $derived.by(() => {
		const [lo = 1, hi = 1] = y.domain();
		return ratioTicks(meta.ratio_ticks, lo * 1.08, hi / 1.08);
	});
	const scale = $derived(width / W);
	const takeaway = $derived(distanceTakeaway(data.cells.length, data.rho));
	const show = (c: DistanceCell) =>
		(tip = { x: x(c.distance) * scale, y: y(c.value) * scale + 10, c });
</script>

<ChartPanel
	id="distance"
	title="Degradation vs split distance"
	sub="One point per (task, OOD split): degradation, geometric mean over models (bar: range over models), against the Magpie k-NN distance of the test set to train, divided by that of the validation set"
	{takeaway}
	notes={[
		'ρ without a p-value: the cells share tasks, splits and models, so they are not independent.',
		...meta.duplicates.map((d) => `${d.note}; excluded.`)
	]}
>
	{#snippet controls()}
		<label class="select">
			<span>Highlight task</span>
			<select bind:value={dataset}>
				<option value="all">All tasks</option>
				{#each datasets as d (d)}<option value={d}>{d}</option>{/each}
			</select>
		</label>
	{/snippet}
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg
				viewBox="0 0 {W} {H}"
				role="img"
				aria-label="Degradation against the distance ratio per task and split"
			>
				<g class="grid">
					{#each yTicks as t (t)}
						<line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">×{t}</text>
					{/each}
					{#each x.ticks(W < 560 ? 4 : 7) as t (t)}
						<line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} />
						<text x={x(t)} y={H - m.b + 16} text-anchor="middle">{t}</text>
					{/each}
				</g>
				<line class="ref" x1={m.l} x2={W - m.r} y1={y(1)} y2={y(1)} />
				<text x={(m.l + W - m.r) / 2} y={H - 6} text-anchor="middle">
					Magpie k-NN distance to train, test / val
				</text>
				<text x={W - m.r - 4} y={m.t + 14} text-anchor="end" class="label">
					Spearman ρ = {fmt(data.rho, 2)}
				</text>
				{#each data.cells as c (c.dataset + c.split)}
					{@const col = colorOf(meta.colors.splits, c.split)}
					{@const dim = dataset !== 'all' && dataset !== c.dataset}
					<g
						class="mark"
						class:dim
						role="button"
						tabindex="0"
						aria-label="{c.dataset}, {c.split}: degradation {fmtRatio(
							c.value
						)}, distance ratio {fmt(c.distance, 2)}"
						onpointerenter={() => show(c)}
						onpointerleave={() => (tip = null)}
						onfocus={() => show(c)}
						onblur={() => (tip = null)}
					>
						<line
							x1={x(c.distance)}
							x2={x(c.distance)}
							y1={y(c.lo)}
							y2={y(c.hi)}
							stroke={col}
							stroke-width="1.2"
							opacity="0.6"
						/>
						<path
							d={markerPath(meta.markers[c.dataset] ?? 'o', 5)}
							transform="translate({x(c.distance)},{y(c.value)})"
							fill={col}
							class="ring"
							stroke-width="1"
						/>
					</g>
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.c.dataset} · {tip.c.split}</div>
					<div>
						degradation {fmtRatio(tip.c.value)} (models {fmt(tip.c.lo, 2)}–{fmt(tip.c.hi, 2)}, n = {tip
							.c.n_models})
					</div>
					<div>distance ratio {fmt(tip.c.distance, 2)}</div>
				</Tooltip>
			{/if}
		</div>
		<SplitDatasetLegend {meta} {splits} {datasets} />
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>task</th>
					<th>split</th>
					<th class="num">distance ratio</th>
					<th class="num">degradation</th>
					<th class="num">range over models</th>
				</tr>
			</thead>
			<tbody>
				{#each data.cells as c (c.dataset + c.split)}
					<tr>
						<td>{c.dataset}</td>
						<td>{c.split}</td>
						<td class="num">{fmt(c.distance, 2)}</td>
						<td class="num">{fmtRatio(c.value)}</td>
						<td class="num">{fmt(c.lo, 2)}–{fmt(c.hi, 2)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	.mark {
		transition: opacity 0.15s;
	}
	.mark.dim {
		opacity: 0.12;
	}
</style>
