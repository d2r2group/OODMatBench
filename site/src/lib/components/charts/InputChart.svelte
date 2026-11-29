<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3-scale';

	import {
		ALL_OOD,
		dodge,
		inputComparison,
		inputRatio,
		inputTakeaway,
		type InputMetric,
		type InputModels
	} from '$lib/charts';
	import { colorOf, fmt, fmtCi, fmtRatio, fmtRatioCi, ratioTicks } from '$lib/transforms';
	import type { Input, InputRow, Meta } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Segmented from '../Segmented.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Explore (b), Fig. 3: composition-only vs structure models per OOD split and over all OOD
	// cells, pooled over each group's models and tasks with 95 % CIs (degradation geometric
	// mean on a log axis, R² median); faint points: each model's own mean over datasets.
	let { rows, lb, meta }: { rows: InputRow[]; lb: InputModels; meta: Meta } = $props();

	let metric = $state<InputMetric>('degradation');
	let width = $state(720);
	type Tip = { x: number; y: number; head: string; lines: string[] };
	let tip = $state<Tip | null>(null);

	const data = $derived(inputComparison(rows, lb, meta, metric));
	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const H = $derived(narrow ? 300 : 320);
	const m = $derived({ l: 50, r: 10, t: 10, b: narrow ? 74 : 40 });
	const iw = $derived(W - m.l - m.r);
	const ih = $derived(H - m.t - m.b);
	const pos = $derived(
		Object.fromEntries(data.groups.map((g, i) => [g, i + (g === ALL_OOD ? 0.4 : 0)]))
	);
	const xmax = $derived((pos[ALL_OOD] ?? data.groups.length - 1) + 0.6);
	const x = $derived(
		scaleLinear()
			.domain([-0.6, xmax])
			.range([m.l, m.l + iw])
	);
	const offsets = $derived(dodge(data.series.length, 0.5));
	const y = $derived.by(() => {
		const vals = data.series.flatMap((s) => [
			...s.points.flatMap((p) => [p.lo, p.hi]),
			...s.models.map((p) => p.value)
		]);
		if (metric === 'degradation')
			return scaleLog()
				.domain([Math.min(...vals) / 1.08, Math.max(...vals) * 1.08])
				.range([m.t + ih, m.t]);
		return scaleLinear()
			.domain([Math.min(0, Math.floor(Math.min(...vals) * 10) / 10), 1])
			.range([m.t + ih, m.t]);
	});
	const ticks = $derived.by(() => {
		const [lo = 1, hi = 1] = y.domain();
		return metric === 'degradation'
			? ratioTicks(meta.ratio_ticks, lo * 1.08, hi / 1.08)
			: scaleLinear().domain([lo, hi]).ticks(5);
	});
	const inputColor = (input: Input) => colorOf(meta.colors.inputs, input);
	const fmtV = (v: number, ci?: [number | null, number | null]) =>
		metric === 'degradation' ? fmtRatioCi(v, ci) : fmtCi(v, ci, 2);
	const label = $derived(metric === 'degradation' ? 'degradation (geometric mean)' : 'R² (median)');
	const takeaway = $derived(inputTakeaway(rows));
	const scale = $derived(width / W);

	function showPoint(
		input: Input,
		n: number,
		p: { group: string; estimate: number; lo: number; hi: number },
		k: number
	) {
		const lines = [`${label}: ${fmtV(p.estimate, [p.lo, p.hi])}`];
		const ratio = metric === 'degradation' ? inputRatio(rows, p.group) : undefined;
		if (ratio)
			lines.push(
				`composition / structure: ${fmt(ratio.estimate, 2)} [${fmt(ratio.lo, 2)}, ${fmt(ratio.hi, 2)}]`
			);
		tip = {
			x: x((pos[p.group] ?? 0) + (offsets[k] ?? 0)) * scale,
			y: y(p.estimate) * scale + 8,
			head: `${input} (${n} model${n === 1 ? '' : 's'}) · ${p.group}`,
			lines
		};
	}
</script>

<ChartPanel
	id="input"
	title="Composition vs structure models"
	sub="Pooled over each group's models and tasks with 95 % bootstrap CIs; faint: each model's own value over tasks"
	{takeaway}
	notes={[
		'The two groups differ in more than their input (architecture, size, training): a comparison of model families, not an ablation.',
		...meta.duplicates.map((d) => `${d.note}; excluded.`)
	]}
>
	{#snippet controls()}
		<Segmented
			label="Metric"
			bind:value={metric}
			options={[
				{ value: 'degradation', label: 'Degradation' },
				{ value: 'r2', label: 'R²' }
			]}
		/>
	{/snippet}
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg
				viewBox="0 0 {W} {H}"
				role="img"
				aria-label="{label} of composition-only and structure models per split"
			>
				<g class="grid">
					{#each ticks as t (t)}
						<line x1={m.l} x2={m.l + iw} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">
							{metric === 'degradation' ? `×${t}` : fmt(t, 1)}
						</text>
					{/each}
				</g>
				{#if metric === 'degradation'}
					<line class="ref" x1={m.l} x2={m.l + iw} y1={y(1)} y2={y(1)} />
				{/if}
				<line
					x1={x((pos[ALL_OOD] ?? 0) - 0.7)}
					x2={x((pos[ALL_OOD] ?? 0) - 0.7)}
					y1={m.t}
					y2={m.t + ih}
					stroke="var(--line)"
				/>
				{#each data.groups as g (g)}
					{@const tx = x(pos[g] ?? 0)}
					{@const ty = m.t + ih + 18}
					{#if narrow}
						<text x={tx} y={ty} text-anchor="end" transform="rotate(-40 {tx} {ty})">{g}</text>
					{:else}
						<text x={tx} y={ty} text-anchor="middle" class:label={g === ALL_OOD}>{g}</text>
					{/if}
				{/each}
				{#each data.series as s, k (s.input)}
					{@const c = inputColor(s.input)}
					{#each s.models as p (p.model + p.group)}
						<circle
							cx={x((pos[p.group] ?? 0) + (offsets[k] ?? 0))}
							cy={y(p.value)}
							r="3"
							fill={c}
							opacity="0.35"
							role="button"
							tabindex="-1"
							aria-label="{p.model}, {p.group}: {fmtV(p.value)}"
							onpointerenter={() =>
								(tip = {
									x: x((pos[p.group] ?? 0) + (offsets[k] ?? 0)) * scale,
									y: y(p.value) * scale + 8,
									head: `${p.model} · ${p.group}`,
									lines: [
										`${metric === 'degradation' ? 'degradation' : 'R²'} over tasks: ${metric === 'degradation' ? fmtRatio(p.value) : fmt(p.value, 2)}`
									]
								})}
							onpointerleave={() => (tip = null)}
						/>
					{/each}
					{#each s.points as p (p.group)}
						{@const px = x((pos[p.group] ?? 0) + (offsets[k] ?? 0))}
						<g
							role="button"
							tabindex="0"
							aria-label="{s.input}, {p.group}: {fmtV(p.estimate, [p.lo, p.hi])}"
							onpointerenter={() => showPoint(s.input, s.members.length, p, k)}
							onpointerleave={() => (tip = null)}
							onfocus={() => showPoint(s.input, s.members.length, p, k)}
							onblur={() => (tip = null)}
						>
							<line x1={px} x2={px} y1={y(p.lo)} y2={y(p.hi)} stroke={c} stroke-width="1.5" />
							<circle class="ring" cx={px} cy={y(p.estimate)} r="5" fill={c} stroke-width="1" />
							<rect
								x={px - 9}
								y={y(p.hi) - 4}
								width="18"
								height={Math.max(12, y(p.lo) - y(p.hi) + 8)}
								fill="transparent"
							/>
						</g>
					{/each}
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.head}</div>
					{#each tip.lines as l (l)}<div>{l}</div>{/each}
				</Tooltip>
			{/if}
		</div>
		<ul class="legend">
			{#each data.series as s (s.input)}
				<li>
					<span class="dot" style:background={inputColor(s.input)}></span>{s.input} ({s.members.join(
						', '
					)})
				</li>
			{/each}
		</ul>
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>group</th>
					{#each data.groups as g (g)}<th class="num">{g}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each data.series as s (s.input)}
					<tr>
						<td>{s.input} ({s.members.length})</td>
						{#each data.groups as g (g)}
							{@const p = s.points.find((q) => q.group === g)}
							<td class="num">{p ? fmtV(p.estimate, [p.lo, p.hi]) : '–'}</td>
						{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	{/snippet}
</ChartPanel>
