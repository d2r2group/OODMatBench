<script lang="ts">
	import { scaleSequential } from 'd3-scale';
	import { interpolateCividis, interpolateRdBu } from 'd3-scale-chromatic';

	import { darkTextOn } from '$lib/charts';
	import { DELTA_LIMIT, elementCells, type ElementCell } from '$lib/detail';
	import { fmt } from '$lib/transforms';
	import type { ElementMaps, Meta } from '$lib/types';
	import Tooltip from '../Tooltip.svelte';

	// Periodic-table map of the test error on materials containing each element (Fig. S8):
	// `random` = nMAE (cividis, light = low), an OOD split = Δ = log2(MAE split / MAE random)
	// clipped at ±DELTA_LIMIT (red: worse than random); grey: in the random map but too few test
	// materials on this split; thick outline: held-out element (elements, ptgroups).
	let {
		meta,
		maps,
		split,
		held = []
	}: { meta: Meta; maps: ElementMaps; split: string; held?: string[] } = $props();

	const uid = $props.id();
	let width = $state(720);
	let active = $state<ElementCell | null>(null);

	const cells = $derived(elementCells(meta, maps, split, held));
	const isDelta = $derived(split !== 'random');
	const range = $derived.by((): [number, number] => {
		const vs = cells.flatMap((c) => (c.value == null ? [] : [c.value]));
		return vs.length ? [Math.min(...vs), Math.max(...vs)] : [0, 1];
	});
	const color = $derived(
		isDelta
			? scaleSequential((t: number) => interpolateRdBu(1 - t))
					.domain([-DELTA_LIMIT, DELTA_LIMIT])
					.clamp(true)
			: scaleSequential((t: number) => interpolateCividis(1 - t)).domain(range)
	);
	const C = 40;
	const cols = $derived(meta.periodic.n_cols);
	const rows = $derived(meta.periodic.n_rows + meta.periodic.f_gap);
	const W = $derived(cols * C);
	const H = $derived(rows * C);
	const scale = $derived(width / W);
	const valueText = (v: number) =>
		isDelta ? `Δ = ${fmt(v, 2)} (×${fmt(2 ** v, 2)} vs random)` : `nMAE ${fmt(v, 3)}`;
	const stops = Array.from({ length: 11 }, (_, k) => k / 10);
</script>

<div class="chart" bind:clientWidth={width}>
	<svg
		viewBox="0 0 {W} {H}"
		role="img"
		aria-label={isDelta
			? `Change of the per-element test error on ${split} vs random`
			: 'Per-element nMAE on the random split'}
	>
		{#each cells as c (c.element)}
			{@const fill =
				c.value != null ? color(c.value) : c.present ? 'var(--surface-2)' : 'transparent'}
			<g
				role="button"
				tabindex={c.present ? 0 : -1}
				aria-label="{c.element}: {c.value == null
					? c.present
						? 'too few test materials'
						: 'not in the test sets'
					: valueText(c.value)}"
				onpointerenter={() => (active = c)}
				onpointerleave={() => (active = null)}
				onfocus={() => (active = c)}
				onblur={() => (active = null)}
			>
				<rect
					x={c.col * C + 1.5}
					y={c.row * C + 1.5}
					width={C - 3}
					height={C - 3}
					rx="3"
					{fill}
					stroke={c.outlined ? 'var(--ink)' : 'var(--line)'}
					stroke-width={c.outlined ? 2.5 : 1}
				/>
				<text
					x={c.col * C + C / 2}
					y={c.row * C + C / 2 + 5}
					text-anchor="middle"
					class="el"
					style:fill={c.value == null
						? 'var(--muted)'
						: darkTextOn(color(c.value))
							? '#1E1B2E'
							: '#FFFFFF'}
				>
					{c.element}
				</text>
			</g>
		{/each}
	</svg>
	{#if active}
		<Tooltip x={(active.col + 0.5) * C * scale} y={(active.row + 1) * C * scale + 4} {width}>
			<div class="h">{active.element}{active.outlined ? ' · held out' : ''}</div>
			<div>
				{active.value == null
					? active.present
						? 'too few test materials on this split'
						: 'not in the test sets'
					: valueText(active.value)}
			</div>
		</Tooltip>
	{/if}
</div>
<div class="legend-row">
	<svg width="180" height="30" aria-hidden="true">
		<defs>
			<linearGradient id="{uid}-g">
				{#each stops as t (t)}
					<stop
						offset="{t * 100}%"
						stop-color={color(
							isDelta ? -DELTA_LIMIT + t * 2 * DELTA_LIMIT : range[0] + t * (range[1] - range[0])
						)}
					/>
				{/each}
			</linearGradient>
		</defs>
		<rect width="180" height="10" rx="2" fill="url(#{uid}-g)" />
		{#if isDelta}
			{#each ['×¼', '×½', '×1', '×2', '×4'] as l, i (l)}
				<text x={i * 45} y="24" text-anchor={i === 0 ? 'start' : i === 4 ? 'end' : 'middle'}>
					{l}
				</text>
			{/each}
		{:else}
			<text x="0" y="24">{fmt(range[0], 2)}</text>
			<text x="180" y="24" text-anchor="end">{fmt(range[1], 2)}</text>
		{/if}
	</svg>
	<span>
		{isDelta
			? 'MAE on this split / on random, per element (clipped at ×¼ and ×4)'
			: 'random-split nMAE on test materials containing the element'}; grey: too few test materials{held.length
			? '; outlined: held out'
			: ''}
	</span>
</div>

<style>
	text.el {
		font: 500 13px var(--font-text);
	}
	.legend-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 4px 12px;
		margin-top: 6px;
		color: var(--muted);
		font-size: 13px;
	}
	.legend-row text {
		fill: var(--muted);
		font: 11px var(--font-text);
	}
</style>
