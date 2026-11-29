<script lang="ts">
	import { scaleLinear } from 'd3-scale';

	import { agreement, agreementTakeaway, dodge, markerPath } from '$lib/charts';
	import { colorOf, fmt } from '$lib/transforms';
	import type { Meta, ValTest } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import SplitDatasetLegend from '../SplitDatasetLegend.svelte';
	import Sym from '../Sym.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Explore (d), Fig. 5: does the (random, ID) validation ranking pick the test ranking? Kendall
	// τ_b between the models' val and test nMAE per (task, split), one marker per task, the mean
	// over tasks as a bar. No CIs: val sets are not resampled.
	let { valTest, meta }: { valTest: Pick<ValTest, 'agreement'>; meta: Meta } = $props();

	let width = $state(720);
	let dataset = $state<string>('all');
	let tip = $state<{ x: number; y: number; head: string; line: string } | null>(null);

	const rows = $derived(agreement(valTest, meta));
	const datasets = $derived(meta.order.datasets);
	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const H = $derived(narrow ? 290 : 300);
	const m = $derived({ l: 46, r: 10, t: 10, b: narrow ? 64 : 30 });
	const x = $derived(
		scaleLinear()
			.domain([-0.6, rows.length - 0.4])
			.range([m.l, W - m.r])
	);
	const minTau = $derived(Math.min(...rows.flatMap((r) => r.points.map((p) => p.tau))));
	const y = $derived(
		scaleLinear()
			.domain([Math.min(-0.5, minTau - 0.1), 1.08])
			.range([H - m.b, m.t])
	);
	const ticks = $derived(y.ticks(6));
	const offsets = $derived(dodge(datasets.length, 0.6));
	const scale = $derived(width / W);
	const takeaway = $derived(agreementTakeaway(rows));
</script>

<ChartPanel
	id="agreement"
	title="Validation vs test ranking"
	sub="Kendall τ_b between the models' validation (ID) and test nMAE ranking per task and split; bar: mean over tasks"
	{takeaway}
	notes={[
		'No CIs: the validation sets are not resampled.',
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
				aria-label="Kendall tau between validation and test ranking per split"
			>
				<g class="grid">
					{#each ticks as t (t)}
						<line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">{fmt(t, 1)}</text>
					{/each}
				</g>
				<line class="ref" x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} />
				{#each rows as r, k (r.split)}
					{@const c = colorOf(meta.colors.splits, r.split)}
					{@const tx = x(k)}
					{@const ty = H - m.b + 18}
					{#if narrow}
						<text x={tx} y={ty} text-anchor="end" transform="rotate(-40 {tx} {ty})">{r.split}</text>
					{:else}
						<text x={tx} y={ty} text-anchor="middle">{r.split}</text>
					{/if}
					{#if r.mean != null}
						<rect
							class="ring"
							x={x(k - 0.38)}
							y={y(r.mean) - 1.5}
							width={x(k + 0.38) - x(k - 0.38)}
							height="3"
							rx="1.5"
							fill={c}
							stroke-width="0.6"
						/>
					{/if}
					{#each r.points as p (p.dataset)}
						{@const px = x(k + (offsets[datasets.indexOf(p.dataset)] ?? 0))}
						<path
							d={markerPath(meta.markers[p.dataset] ?? 'o', 4.5)}
							transform="translate({px},{y(p.tau)})"
							fill={c}
							class="ring mark"
							class:dim={dataset !== 'all' && dataset !== p.dataset}
							stroke-width="1"
							role="button"
							tabindex="0"
							aria-label="{p.dataset}, {r.split}: tau {fmt(p.tau, 2)}"
							onpointerenter={() =>
								(tip = {
									x: px * scale,
									y: y(p.tau) * scale + 10,
									head: `${p.dataset} · ${r.split}`,
									line: `τ_b val vs test = ${fmt(p.tau, 2)}`
								})}
							onpointerleave={() => (tip = null)}
							onfocus={() =>
								(tip = {
									x: px * scale,
									y: y(p.tau) * scale + 10,
									head: `${p.dataset} · ${r.split}`,
									line: `τ_b val vs test = ${fmt(p.tau, 2)}`
								})}
							onblur={() => (tip = null)}
						/>
					{/each}
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.head}</div>
					<div><Sym text={tip.line} /></div>
				</Tooltip>
			{/if}
		</div>
		<SplitDatasetLegend {meta} splits={[]} {datasets} />
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>task</th>
					{#each rows as r (r.split)}<th class="num">{r.split}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each datasets as d (d)}
					<tr>
						<td>{d}</td>
						{#each rows as r (r.split)}
							{@const p = r.points.find((q) => q.dataset === d)}
							<td class="num">{p ? fmt(p.tau, 2) : '–'}</td>
						{/each}
					</tr>
				{/each}
				<tr>
					<td>mean</td>
					{#each rows as r (r.split)}<td class="num"><b>{fmt(r.mean, 2)}</b></td>{/each}
				</tr>
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	.mark {
		transition: opacity 0.15s;
	}
	.mark.dim {
		opacity: 0.15;
	}
</style>
