<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear, scaleLog } from 'd3-scale';

	import { dodge } from '$lib/charts';
	import type { DotSeries } from '$lib/detail';
	import { fmt, ratioTicks } from '$lib/transforms';
	import type { Meta } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Tooltip from '../Tooltip.svelte';

	// A CI dot chart in a panel (Figs S2 b, S3; per-split comparisons): categories along x, one
	// dodged series per model, each point with its 95 % CI whisker. `log`: ratio axis with the
	// figures' ticks and the dashed line at ×1; else linear (R² from `floor`, whiskers below it cut
	// with ▼ and the true bound in the tooltip). The table view lists every value with its CI.
	let {
		id,
		title,
		sub,
		cats,
		series,
		meta,
		log = false,
		floor,
		axisLabel,
		takeaway,
		notes = [],
		controls,
		catColors
	}: {
		id?: string;
		title: string;
		sub: string;
		cats: string[];
		series: DotSeries[];
		meta: Meta;
		log?: boolean;
		floor?: number;
		axisLabel: string;
		takeaway?: string;
		notes?: string[];
		controls?: Snippet;
		/** Colour of each category's points (e.g. split or model colours) instead of the series'. */
		catColors?: Record<string, string>;
	} = $props();

	let width = $state(720);
	type Tip = { x: number; y: number; head: string; line: string; note?: string };
	let tip = $state<Tip | null>(null);

	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const longCats = $derived(cats.some((c) => c.length > 9));
	const H = $derived(narrow ? 280 : 300);
	const m = $derived({ l: 54, r: 10, t: 12, b: narrow || longCats ? 70 : 34 });
	const x = $derived(
		scaleLinear()
			.domain([-0.5, cats.length - 0.5])
			.range([m.l, W - m.r])
	);
	const offsets = $derived(dodge(series.length, series.length > 1 ? 0.7 : 0));
	const values = $derived(
		series.flatMap((s) =>
			s.points.flatMap((p) => [p.value, p.lo ?? p.value, p.hi ?? p.value]).filter(Number.isFinite)
		)
	);
	const y = $derived.by(() => {
		const lo = Math.min(...values);
		const hi = Math.max(...values);
		if (log)
			return scaleLog()
				.domain([Math.min(lo, 1) / 1.08, Math.max(hi, 1) * 1.08])
				.range([H - m.b, m.t]);
		const bottom = floor ?? Math.min(0, lo);
		return scaleLinear()
			.domain([bottom, Math.max(hi, bottom + 0.1) * 1.05])
			.range([H - m.b, m.t])
			.nice();
	});
	const ticks = $derived.by(() => {
		const [lo = 1, hi = 1] = y.domain();
		return log ? ratioTicks(meta.ratio_ticks, lo * 1.08, hi / 1.08) : y.ticks(5);
	});
	const bottom = $derived(y.domain()[0] ?? 0);
	const clip = (v: number) => (!log && v < bottom ? bottom : v);
	const text = (v: number) => (log ? `×${fmt(v, 2)}` : fmt(v, 3));
	const ciText = (p: DotSeries['points'][number]) =>
		p.lo == null || p.hi == null
			? text(p.value)
			: `${text(p.value)} [${fmt(p.lo, log ? 2 : 3)}, ${fmt(p.hi, log ? 2 : 3)}]`;
	const colorOfPoint = (s: DotSeries, cat: string) => catColors?.[cat] ?? s.color;
	const scale = $derived(width / W);

	function show(s: DotSeries, p: DotSeries['points'][number], k: number) {
		const i = cats.indexOf(p.cat);
		tip = {
			x: x(i + (offsets[k] ?? 0)) * scale,
			y: y(clip(p.value)) * scale + 10,
			head: series.length > 1 ? `${s.name} · ${p.cat}` : p.cat,
			line: `${axisLabel}: ${ciText(p)}`,
			note: p.note
		};
	}
</script>

<ChartPanel {id} {title} {sub} {takeaway} {notes} {controls}>
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}: {axisLabel}">
				<g class="grid">
					{#each ticks as t (t)}
						<line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">{log ? `×${t}` : fmt(t, 1)}</text>
					{/each}
				</g>
				{#if log}
					<line class="ref" x1={m.l} x2={W - m.r} y1={y(1)} y2={y(1)} />
				{/if}
				<text
					x="14"
					y={(m.t + H - m.b) / 2}
					text-anchor="middle"
					transform="rotate(-90 14 {(m.t + H - m.b) / 2})"
				>
					{axisLabel}
				</text>
				{#each cats as c, i (c)}
					{@const tx = x(i)}
					{@const ty = H - m.b + 18}
					{#if i > 0 && series.length > 1}
						<line
							x1={x(i - 0.5)}
							x2={x(i - 0.5)}
							y1={m.t}
							y2={H - m.b}
							stroke="var(--line)"
							stroke-dasharray="2 3"
						/>
					{/if}
					{#if narrow || longCats}
						<text x={tx} y={ty} text-anchor="end" transform="rotate(-35 {tx} {ty})">{c}</text>
					{:else}
						<text x={tx} y={ty} text-anchor="middle">{c}</text>
					{/if}
				{/each}
				{#each series as s, k (s.name)}
					{#each s.points as p (p.cat)}
						{@const px = x(cats.indexOf(p.cat) + (offsets[k] ?? 0))}
						{@const col = colorOfPoint(s, p.cat)}
						<g
							class="mark"
							class:dim={p.dim}
							role="button"
							tabindex="0"
							aria-label="{s.name}, {p.cat}: {ciText(p)}"
							onpointerenter={() => show(s, p, k)}
							onpointerleave={() => (tip = null)}
							onfocus={() => show(s, p, k)}
							onblur={() => (tip = null)}
						>
							{#if p.lo != null && p.hi != null}
								<line
									x1={px}
									x2={px}
									y1={y(clip(p.lo))}
									y2={y(clip(p.hi))}
									stroke={col}
									stroke-width="1.6"
								/>
								{#if !log && p.lo < bottom}
									<path
										d="M{px - 3.5},{y(bottom) - 4}L{px + 3.5},{y(bottom) - 4}L{px},{y(bottom) + 1}Z"
										fill={col}
									/>
								{/if}
							{/if}
							<circle class="ring" cx={px} cy={y(clip(p.value))} r="4.5" fill={col} />
							<rect
								x={px - 8}
								y={y(clip(p.hi ?? p.value)) - 6}
								width="16"
								height={Math.max(14, y(clip(p.lo ?? p.value)) - y(clip(p.hi ?? p.value)) + 12)}
								fill="transparent"
							/>
						</g>
					{/each}
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.head}</div>
					<div>{tip.line}</div>
					{#if tip.note}<div class="m">{tip.note}</div>{/if}
				</Tooltip>
			{/if}
		</div>
		{#if series.length > 1}
			<ul class="legend">
				{#each series as s (s.name)}
					<li><span class="dot" style:background={s.color}></span>{s.name}</li>
				{/each}
			</ul>
		{/if}
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th></th>
					{#each series as s (s.name)}<th class="num">{s.name}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each cats as c (c)}
					<tr>
						<td>{c}</td>
						{#each series as s (s.name)}
							{@const p = s.points.find((q) => q.cat === c)}
							<td class="num" class:dup={p?.dim}>{p ? ciText(p) : '–'}</td>
						{/each}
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
		opacity: 0.35;
	}
</style>
