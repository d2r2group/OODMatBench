<script lang="ts">
	import { scaleLinear } from 'd3-scale';

	import { ALL_OOD, rankChanges, rankTakeaway, type RankPoint } from '$lib/charts';
	import { colorOf, fmt, oodSplits } from '$lib/transforms';
	import type { Meta, Ranks } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Explore (c), Fig. 4: each model's rank (1 = lowest nMAE) on random, each OOD split and the
	// headline, with Kendall τ_b of each ranking vs the random one; lines join a model's ranks in
	// split order only to make swaps easy to follow. Hover: rank interval and P(rank).
	let { ranks, meta }: { ranks: Ranks; meta: Meta } = $props();

	let width = $state(720);
	let hover = $state<string | null>(null);
	let tip = $state<{ x: number; y: number; model: string; p: RankPoint } | null>(null);

	const data = $derived(rankChanges(ranks, meta));
	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const m = $derived({
		l: narrow ? 74 : 86,
		r: narrow ? 74 : 86,
		t: narrow ? 10 : 30,
		b: narrow ? 60 : 28
	});
	const rowH = $derived(narrow ? 30 : 34);
	const H = $derived(m.t + rowH * data.nModels + m.b);
	const pos = $derived(
		Object.fromEntries(data.groups.map((g, i) => [g, i + (g === ALL_OOD ? 0.4 : 0)]))
	);
	const x = $derived(
		scaleLinear()
			.domain([0, pos[ALL_OOD] ?? data.groups.length - 1])
			.range([m.l, W - m.r])
	);
	const y = $derived(
		scaleLinear()
			.domain([1, data.nModels])
			.range([m.t + rowH / 2, m.t + rowH * (data.nModels - 0.5)])
	);
	const pathOf = (pts: RankPoint[]) =>
		'M' +
		pts
			.filter((p) => p.group !== ALL_OOD)
			.map((p) => `${x(pos[p.group] ?? 0)},${y(p.rank)}`)
			.join('L');
	const drawOrder = $derived(
		[...data.series].sort((a, b) => Number(a.model === hover) - Number(b.model === hover))
	);
	const takeaway = $derived(rankTakeaway(data.tau, oodSplits(meta)));
	const scale = $derived(width / W);
	const n = $derived(data.nModels);
</script>

<ChartPanel
	id="ranks"
	title="Rank changes from random to OOD"
	sub="Rank of each model (1 = lowest nMAE, mean over tasks) per split and over all OOD cells; τ_b: Kendall rank correlation with the random ranking"
	{takeaway}
	notes={[
		`τ_b = (pairs of models in the same order − pairs swapped) / all ${(n * (n - 1)) / 2} pairs; each swapped pair lowers it by ${fmt(2 / ((n * (n - 1)) / 2), 3)}.`,
		...(narrow ? ['On a narrow screen the τ_b values are in the table view.'] : []),
		...meta.duplicates.map((d) => `${d.note}; excluded.`)
	]}
>
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg viewBox="0 0 {W} {H}" role="img" aria-label="Rank of each model per split">
				<line
					x1={x((pos[ALL_OOD] ?? 0) - 0.7)}
					x2={x((pos[ALL_OOD] ?? 0) - 0.7)}
					y1={m.t - 6}
					y2={H - m.b}
					stroke="var(--line)"
				/>
				{#each data.groups as g (g)}
					{@const t = data.tau[g]}
					{@const tx = x(pos[g] ?? 0)}
					{#if t && !narrow}
						<text x={tx} y={m.t - 12} text-anchor="middle">
							<title>Kendall tau-b {fmt(t.estimate, 2)} [{fmt(t.lo, 2)}, {fmt(t.hi, 2)}]</title>
							τ<tspan class="idx" dy="3">b</tspan><tspan dx="3" dy="-3">{fmt(t.estimate, 2)}</tspan>
						</text>
					{/if}
					{@const ty = H - m.b + 18}
					{#if narrow}
						<text x={tx} y={ty} text-anchor="end" transform="rotate(-40 {tx} {ty})">{g}</text>
					{:else}
						<text x={tx} y={ty} text-anchor="middle" class:label={g === ALL_OOD}>{g}</text>
					{/if}
				{/each}
				{#each drawOrder as s (s.model)}
					{@const c = colorOf(meta.colors.models, s.model)}
					{@const first = s.points[0]}
					{@const last = s.points.at(-1)}
					<g
						class="series"
						class:dim={hover != null && hover !== s.model}
						role="group"
						aria-label={s.model}
						onpointerenter={() => (hover = s.model)}
						onpointerleave={() => (hover = null)}
					>
						<path class="ring" d={pathOf(s.points)} fill="none" stroke-width="3.4" />
						<path d={pathOf(s.points)} fill="none" stroke={c} stroke-width="2" />
						{#each s.points as p (p.group)}
							{@const px = x(pos[p.group] ?? 0)}
							<circle
								class="ring"
								cx={px}
								cy={y(p.rank)}
								r="5"
								fill={c}
								stroke-width="1"
								role="button"
								tabindex="0"
								aria-label="{s.model}, {p.group}: rank {p.rank}, interval {p.lo}–{p.hi}"
								onpointerenter={() =>
									(tip = { x: px * scale, y: y(p.rank) * scale + 10, model: s.model, p })}
								onpointerleave={() => (tip = null)}
								onfocus={() => {
									hover = s.model;
									tip = { x: px * scale, y: y(p.rank) * scale + 10, model: s.model, p };
								}}
								onblur={() => {
									hover = null;
									tip = null;
								}}
							/>
						{/each}
						{#if first}
							<text
								class="label"
								x={x(pos[first.group] ?? 0) - 12}
								y={y(first.rank) + 4}
								text-anchor="end"
							>
								{s.model}
							</text>
						{/if}
						{#if last}
							<text class="label" x={x(pos[last.group] ?? 0) + 12} y={y(last.rank) + 4}>
								{s.model}
							</text>
						{/if}
					</g>
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.model} · {tip.p.group}</div>
					<div>rank {tip.p.rank}, 95 % interval {tip.p.lo}–{tip.p.hi}</div>
					<div>P(rank {tip.p.rank}) = {fmt(tip.p.p_rank, 2)}</div>
				</Tooltip>
			{/if}
		</div>
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>model</th>
					{#each data.groups as g (g)}<th class="num">{g}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each data.series as s (s.model)}
					<tr>
						<td>{s.model}</td>
						{#each data.groups as g (g)}
							{@const p = s.points.find((q) => q.group === g)}
							<td class="num">
								{p ? (p.lo === p.hi ? `${p.rank}` : `${p.rank} (${p.lo}–${p.hi})`) : '–'}
							</td>
						{/each}
					</tr>
				{/each}
				<tr>
					<td>τ<sub>b</sub> vs random</td>
					{#each data.groups as g (g)}
						{@const t = data.tau[g]}
						<td class="num">
							{t ? `${fmt(t.estimate, 2)} [${fmt(t.lo, 2)}, ${fmt(t.hi, 2)}]` : '–'}
						</td>
					{/each}
				</tr>
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	.idx {
		font-size: 0.75em;
	}
	.series {
		transition: opacity 0.15s;
	}
	.series.dim {
		opacity: 0.2;
	}
</style>
