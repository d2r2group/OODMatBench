<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3-scale';

	import {
		deoverlap,
		groupSpans,
		profile,
		type ProfileMetric,
		type InputModels
	} from '$lib/charts';
	import { colorOf, fmt, fmtCi, fmtRatio, fmtRatioCi, ratioTicks } from '$lib/transforms';
	import type { Input, Meta } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Segmented from '../Segmented.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Overview main panel (DESIGN.md §5): per-split degradation (geometric mean over datasets, log
	// axis, ×1 dashed) or nMAE (mean over datasets, `random` first) of every model, one line per
	// model with direct labels; `hover` is shared with the ranking panel.
	let {
		lb,
		meta,
		takeaway,
		hover = $bindable(null)
	}: {
		lb: InputModels;
		meta: Meta;
		takeaway: string;
		hover?: string | null;
	} = $props();

	let metric = $state<ProfileMetric>('degradation');
	let input = $state<'all' | Input>('all');
	let width = $state(720);
	let active = $state<number | null>(null);

	const data = $derived(profile(lb, meta, metric));
	const splitLabel = $derived(Object.fromEntries(meta.splits.map((s) => [s.name, s.label])));

	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const H = $derived(narrow ? 300 : 360);
	const m = $derived({ l: 46, r: narrow ? 86 : 104, t: 12, b: narrow ? 96 : 64 });
	const iw = $derived(W - m.l - m.r);
	const ih = $derived(H - m.t - m.b);
	const x = $derived((i: number) =>
		data.splits.length === 1 ? m.l + iw / 2 : m.l + (i * iw) / (data.splits.length - 1)
	);
	const values = $derived(data.series.flatMap((s) => s.points.map((p) => p.value)));
	const y = $derived.by(() => {
		if (metric === 'degradation') {
			const lo = Math.min(0.95, Math.min(...values) / 1.08);
			const hi = Math.max(...values) * 1.08;
			return scaleLog()
				.domain([lo, hi])
				.range([m.t + ih, m.t]);
		}
		return scaleLinear()
			.domain([0, Math.ceil(Math.max(...values) * 10) / 10])
			.range([m.t + ih, m.t]);
	});
	const ticks = $derived.by(() => {
		const [lo = 1, hi = 1] = y.domain();
		return metric === 'degradation'
			? ratioTicks(meta.ratio_ticks, lo * 1.08, hi / 1.08)
			: scaleLinear().domain([lo, hi]).ticks(5);
	});
	const tickLabel = (t: number) => (metric === 'degradation' ? `×${t}` : fmt(t, 1));
	const spans = $derived(groupSpans(meta, data.splits));
	const shortLabel: Record<string, string> = {
		composition: 'comp.',
		chemsys: 'chemsys',
		pointgroup: 'pointgr.',
		sgnum: 'sgnum',
		crystalsys: 'crystal.',
		elements: 'elem.',
		ptgroups: 'ptgr.',
		random: 'random'
	};

	const on = (s: { model: string; input: Input }) =>
		hover ? s.model === hover : input === 'all' || s.input === input;
	const dimming = $derived(hover != null || input !== 'all');
	// Highlighted series last, so they are drawn on top.
	const drawOrder = $derived([...data.series].sort((a, b) => Number(on(a)) - Number(on(b))));
	const labels = $derived.by(() => {
		const ends = data.series.map((s) => y(s.points.at(-1)?.value ?? 1));
		const pos = deoverlap(ends, 14, m.t, m.t + ih);
		return data.series.map((s, i) => ({ model: s.model, y: pos[i] }));
	});

	const path = (pts: { split: string; value: number }[]) =>
		'M' + pts.map((p) => `${x(data.splits.indexOf(p.split))},${y(p.value)}`).join('L');
	const valueText = (v: number, ci: [number | null, number | null] | undefined) =>
		metric === 'degradation' ? fmtRatioCi(v, ci) : fmtCi(v, ci);
	const tipRows = $derived.by(() => {
		if (active == null) return [];
		const split = data.splits[active];
		return data.series
			.flatMap((s) => {
				const p = s.points.find((q) => q.split === split);
				return p ? [{ model: s.model, ...p }] : [];
			})
			.sort((a, b) => b.value - a.value);
	});
	const subtitle = $derived(
		metric === 'degradation'
			? 'OOD MAE / random MAE per split, geometric mean over tasks (log scale; ×1 = no OOD penalty)'
			: 'nMAE per split (test MAE / task MAD), mean over tasks'
	);
</script>

<ChartPanel
	id="profile"
	title={metric === 'degradation' ? 'Degradation profile' : 'Error per split'}
	sub={subtitle}
	{takeaway}
	notes={meta.duplicates.map((d) => `${d.note}; excluded from every aggregate.`)}
>
	{#snippet controls()}
		<Segmented
			label="Metric"
			bind:value={metric}
			options={[
				{ value: 'degradation', label: 'Degradation' },
				{ value: 'nmae', label: 'nMAE' }
			]}
		/>
		<Segmented
			label="Input"
			bind:value={input}
			options={[
				{ value: 'all', label: 'All' },
				{ value: 'composition', label: 'Composition' },
				{ value: 'structure', label: 'Structure' }
			]}
		/>
	{/snippet}
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg
				viewBox="0 0 {W} {H}"
				role="img"
				aria-label="{metric === 'degradation' ? 'Degradation' : 'nMAE'} per split and model"
			>
				<g class="grid">
					{#each ticks as t (t)}
						<line x1={m.l} x2={m.l + iw} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">{tickLabel(t)}</text>
					{/each}
				</g>
				{#if metric === 'degradation'}
					<line class="ref" x1={m.l} x2={m.l + iw} y1={y(1)} y2={y(1)} />
				{/if}
				{#each data.splits as s, i (s)}
					{@const ty = m.t + ih + 18}
					{#if narrow}
						<text x={x(i)} y={ty} text-anchor="end" transform="rotate(-40 {x(i)} {ty})">
							{shortLabel[s] ?? s}
						</text>
					{:else}
						<text x={x(i)} y={ty} text-anchor="middle">{s}</text>
					{/if}
				{/each}
				{#each spans as g (g.label)}
					{@const x0 = x(g.from) - 14}
					{@const x1 = x(g.to) + 14}
					{@const yb = m.t + ih + (narrow ? 62 : 32)}
					<path d="M{x0},{yb} v4 H{x1} v-4" fill="none" stroke="var(--line)" />
					<text class="group" x={(x0 + x1) / 2} y={yb + 18} text-anchor="middle">{g.label}</text>
				{/each}
				{#if active != null}
					<line class="cross" x1={x(active)} x2={x(active)} y1={m.t} y2={m.t + ih} />
				{/if}
				{#each drawOrder as s (s.model)}
					{@const color = colorOf(meta.colors.models, s.model)}
					<g class="series" class:dim={dimming && !on(s)}>
						<path class="ring" d={path(s.points)} fill="none" stroke-width="3.4" />
						<path d={path(s.points)} fill="none" stroke={color} stroke-width="2" />
						{#each s.points as p (p.split)}
							<circle
								class="ring"
								cx={x(data.splits.indexOf(p.split))}
								cy={y(p.value)}
								r="4.5"
								fill={color}
								stroke-width="1"
							/>
						{/each}
						<text
							class="label"
							x={x(data.splits.length - 1) + 10}
							y={(labels.find((l) => l.model === s.model)?.y ?? 0) + 4}
						>
							{s.model}
						</text>
					</g>
				{/each}
				{#each data.splits as s, i (s)}
					{@const step = data.splits.length > 1 ? iw / (data.splits.length - 1) : iw}
					<rect
						class="hit"
						x={x(i) - step / 2}
						y={m.t}
						width={step}
						height={ih}
						tabindex="0"
						role="button"
						aria-label="{s}: values of every model"
						onpointerenter={() => (active = i)}
						onpointerleave={() => (active = null)}
						onfocus={() => (active = i)}
						onblur={() => (active = null)}
					/>
				{/each}
			</svg>
			{#if active != null}
				<Tooltip x={(x(active) * width) / W} y={8} {width}>
					<div class="h">
						{splitLabel[data.splits[active] ?? ''] ?? data.splits[active]} · {metric ===
						'degradation'
							? 'degradation'
							: 'nMAE'}
					</div>
					{#each tipRows as r (r.model)}
						<div class="r">
							<span class="dot" style:background={colorOf(meta.colors.models, r.model)}></span>
							<span class="n">{r.model}</span>
							<span>{valueText(r.value, r.ci)}</span>
						</div>
					{/each}
				</Tooltip>
			{/if}
		</div>
		<ul class="legend">
			{#each data.series as s (s.model)}
				<li onpointerenter={() => (hover = s.model)} onpointerleave={() => (hover = null)}>
					<span class="dot" style:background={colorOf(meta.colors.models, s.model)}></span>{s.model}
				</li>
			{/each}
		</ul>
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>model</th>
					{#each data.splits as s (s)}<th class="num">{s}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each data.series as s (s.model)}
					<tr>
						<td>
							<span class="dot" style:background={colorOf(meta.colors.models, s.model)}></span>
							{s.model}
						</td>
						{#each data.splits as sp (sp)}
							{@const p = s.points.find((q) => q.split === sp)}
							<td class="num">
								{p ? (metric === 'degradation' ? fmtRatio(p.value) : fmt(p.value)) : '–'}
							</td>
						{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	.series {
		transition: opacity 0.15s;
	}
	.series.dim {
		opacity: 0.15;
	}
	.cross {
		stroke: var(--muted);
	}
	.hit {
		fill: transparent;
	}
	text.group {
		fill: var(--ink-2);
		font-weight: 500;
	}
	.legend li {
		cursor: default;
	}
</style>
