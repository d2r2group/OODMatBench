<script lang="ts">
	import { scaleLinear, scaleSequential, scaleSequentialLog } from 'd3-scale';
	import { interpolateCividis } from 'd3-scale-chromatic';

	import {
		bestCounts,
		cellLabel,
		darkTextOn,
		heatmap,
		logTicks,
		MEAN,
		MEAN_METRICS,
		sig,
		type CellMetric,
		type HeatCell,
		type RunCell
	} from '$lib/charts';
	import { fallbackText } from '$lib/detail';
	import {
		FEW_GROUPS_MARK,
		fewGroupsText,
		fmt,
		fmtCi,
		fmtRatioCi,
		unitLabel
	} from '$lib/transforms';
	import type { BySplit, Dataset, Meta, ModelSummary } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Segmented from '../Segmented.svelte';
	import Tooltip from '../Tooltip.svelte';

	// Explore (a), Fig. 2: model × split test metric of one task or the means over tasks, own
	// colour scale per panel (log for errors and degradation: cividis, light = better), the best
	// cell per split bold, the duplicate split hatched grey with †. Task panels also mark the splits
	// with few held-out groups (‡) and outline the cells worse than the train-mean dummy (dashed).
	// `fixed`: show only that task (a task page), without the task select.
	let {
		data,
		meta,
		datasets,
		fixed
	}: {
		data: { models: Pick<ModelSummary, 'name'>[]; by_split: BySplit[]; results: RunCell[] };
		meta: Meta;
		datasets: Dataset[];
		fixed?: string;
	} = $props();

	const uid = $props.id();
	let picked = $state(MEAN);
	const dataset = $derived(fixed ?? picked);
	let chosen = $state<CellMetric>('nmae');
	let width = $state(720);
	let active = $state<HeatCell | null>(null);
	let tip = $state<{ x: number; y: number }>({ x: 0, y: 0 });

	const METRICS: { value: CellMetric; label: string; title: string }[] = [
		{ value: 'nmae', label: 'nMAE', title: 'test MAE / task MAD' },
		{ value: 'mae', label: 'MAE', title: "test MAE in the task's unit" },
		{ value: 'rmse', label: 'RMSE', title: "test RMSE in the task's unit" },
		{ value: 'r2', label: 'R²', title: 'test R²' },
		{ value: 'degradation', label: 'Degradation', title: 'OOD MAE / random MAE' }
	];
	const disabled = $derived(
		dataset === MEAN ? METRICS.map((o) => o.value).filter((v) => !MEAN_METRICS.includes(v)) : []
	);
	$effect(() => {
		if (disabled.includes(chosen)) chosen = 'nmae';
	});

	const ds = $derived(datasets.find((d) => d.name === dataset));
	// The mean panel has no MAE or RMSE: fall back to nMAE at once (the effect then syncs the toggle).
	const metric = $derived<CellMetric>(disabled.includes(chosen) ? 'nmae' : chosen);
	const hm = $derived(heatmap(data, meta, dataset, metric));
	const color = $derived.by(() => {
		const [lo, hi] = hm.domain;
		if (!hm.log) return scaleSequential(interpolateCividis).domain([lo, hi]).clamp(true);
		return scaleSequentialLog((t: number) => interpolateCividis(1 - t))
			.domain([lo, hi])
			.clamp(true);
	});
	const legendTicks = $derived(
		hm.log ? logTicks(hm.domain[0], hm.domain[1]) : scaleLinear().domain(hm.domain).ticks(4)
	);

	const W = $derived(Math.max(300, width));
	const narrow = $derived(W < 560);
	const m = $derived({ l: narrow ? 84 : 96, r: 4, t: 4, b: narrow ? 64 : 30 });
	const cw = $derived((W - m.l - m.r) / hm.splits.length);
	const ch = 30;
	const gridH = $derived(hm.models.length * ch);
	const H = $derived(m.t + gridH + m.b + 60);
	const legendY = $derived(m.t + gridH + m.b + 22);
	// Cell labels shrink on narrow cells and give way to the tooltip and table below 24 px.
	const cellFont = $derived(cw < 36 ? 9 : 11);
	const legendW = $derived(Math.min(260, W - m.l - m.r));

	const metricName = $derived(METRICS.find((o) => o.value === metric)?.label ?? metric);
	const unit = $derived(
		metric === 'mae' || metric === 'rmse' ? (ds ? unitLabel(ds.unit) : '') : ''
	);
	const valueText = (c: HeatCell) =>
		metric === 'degradation'
			? fmtRatioCi(c.value, c.ci)
			: fmtCi(c.value, c.ci, metric === 'r2' ? 2 : 3);
	const panelName = $derived(dataset === MEAN ? 'mean over tasks' : dataset);
	const panelTitle = $derived(dataset === MEAN ? 'Mean over tasks' : dataset);
	const dupNote = $derived(meta.duplicates.find((d) => d.dataset === dataset)?.note);
	// Per split column: held-out groups if few (task panels only), and whether any cell is worse
	// than the dummy.
	const fewCols = $derived(hm.splits.map((_, j) => hm.rows[0]?.[j]?.fewGroups));
	const anyWorse = $derived(hm.rows.some((row) => row.some((c) => c.worse)));
	const splitName = (s: string, j: number) => (fewCols[j] != null ? `${s}${FEW_GROUPS_MARK}` : s);
	const takeaway = $derived.by(() => {
		const counts = bestCounts(hm);
		const top = counts[0];
		const n = hm.rows[0]?.filter((c) => !c.duplicate && c.value != null).length ?? 0;
		if (!top) return '';
		const what = hm.higherIsBetter ? 'highest' : metric === 'degradation' ? 'least' : 'lowest';
		return `${panelTitle}: ${top.model} has the ${what} ${metricName} on ${top.n} of ${n} splits.`;
	});
	const sub = $derived(
		{
			nmae: 'nMAE (test MAE / task MAD)',
			mae: `Test MAE${unit ? ` [${unit}]` : ''}`,
			rmse: `Test RMSE${unit ? ` [${unit}]` : ''}`,
			r2: 'Test R²',
			degradation: 'Degradation: OOD MAE / random MAE'
		}[metric] +
			(dataset === MEAN
				? metric === 'r2'
					? ', median over tasks'
					: metric === 'degradation'
						? ', geometric mean over tasks'
						: ', mean over tasks'
				: '') +
			`; colour scale of this panel${hm.log ? ' (log)' : ''}; bold: ${hm.higherIsBetter ? 'highest' : 'lowest'} per split`
	);

	function show(c: HeatCell, i: number, j: number) {
		active = c;
		const s = width / W;
		tip = { x: (m.l + (j + 0.5) * cw) * s, y: (m.t + (i + 1) * ch) * s + 4 };
	}
</script>

<ChartPanel
	id="heatmap"
	title="Error per task and split"
	{sub}
	{takeaway}
	notes={[
		...(dupNote ? [`${dupNote}; never in an aggregate.`] : []),
		...(dataset === MEAN ? ['Duplicate split excluded from the means.'] : []),
		...(fewCols.some((n) => n != null)
			? [
					`${FEW_GROUPS_MARK} at most ${meta.few_groups_max} held-out groups: the CI covers material sampling only, not which group was held out.`
				]
			: []),
		...(anyWorse
			? [
					'Dashed outline (* in the table): test MAE above that of always predicting the mean training target.'
				]
			: [])
	]}
>
	{#snippet controls()}
		{#if !fixed}
			<label class="select">
				<span>Task</span>
				<select bind:value={picked}>
					<option value={MEAN}>Mean over tasks</option>
					{#each datasets as d (d.name)}
						<option value={d.name}>{d.name}</option>
					{/each}
				</select>
			</label>
		{/if}
		<Segmented label="Metric" bind:value={chosen} options={METRICS} {disabled} />
	{/snippet}
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg
				viewBox="0 0 {W} {H}"
				role="img"
				aria-label="{metricName} per model and split, {panelName}"
			>
				<defs>
					<pattern
						id="{uid}-hatch"
						width="6"
						height="6"
						patternUnits="userSpaceOnUse"
						patternTransform="rotate(45)"
					>
						<rect width="6" height="6" fill={meta.colors.duplicate} />
						<line x1="0" y1="0" x2="0" y2="6" stroke="#999999" stroke-width="1.5" />
					</pattern>
				</defs>
				{#each hm.models as model, i (model)}
					<text x={m.l - 8} y={m.t + i * ch + ch / 2 + 4} text-anchor="end" class="label">
						{model}
					</text>
				{/each}
				{#each hm.splits as s, j (s)}
					{@const tx = m.l + (j + 0.5) * cw}
					{@const ty = m.t + gridH + 16}
					{#if narrow}
						<text x={tx} y={ty} text-anchor="end" transform="rotate(-40 {tx} {ty})">
							{splitName(s, j)}
						</text>
					{:else}
						<text x={tx} y={ty} text-anchor="middle">{splitName(s, j)}</text>
					{/if}
				{/each}
				{#each hm.rows as row, i (hm.models[i])}
					{#each row as c, j (c.split)}
						{@const fill = c.duplicate
							? `url(#${uid}-hatch)`
							: c.value == null
								? 'var(--surface-2)'
								: color(c.value)}
						{@const dark = c.duplicate || c.value == null || darkTextOn(color(c.value))}
						<g
							role="button"
							tabindex="0"
							aria-label="{c.model}, {c.split}: {cellLabel(metric, c.value)}"
							onpointerenter={() => show(c, i, j)}
							onpointerleave={() => (active = null)}
							onfocus={() => show(c, i, j)}
							onblur={() => (active = null)}
						>
							<rect
								x={m.l + j * cw + 1}
								y={m.t + i * ch + 1}
								width={cw - 2}
								height={ch - 2}
								rx="3"
								{fill}
								class:worse={c.worse}
							/>
							<text
								class="cell"
								class:best={c.best}
								x={m.l + (j + 0.5) * cw}
								y={m.t + i * ch + ch / 2 + 4}
								text-anchor="middle"
								style:fill={c.duplicate ? '#595959' : dark ? '#1E1B2E' : '#FFFFFF'}
								style:font-size="{cellFont}px"
							>
								{cw < 24 ? '' : cellLabel(metric, c.value)}{c.duplicate && i === 0
									? meta.duplicate_mark
									: ''}
							</text>
						</g>
					{/each}
				{/each}
				<g transform="translate({m.l},{legendY})">
					<defs>
						<linearGradient id="{uid}-grad">
							{#each Array.from({ length: 11 }, (_, k) => k / 10) as t (t)}
								{@const v = hm.log
									? Math.exp(
											Math.log(hm.domain[0]) + t * (Math.log(hm.domain[1]) - Math.log(hm.domain[0]))
										)
									: hm.domain[0] + t * (hm.domain[1] - hm.domain[0])}
								<stop offset="{t * 100}%" stop-color={color(v)} />
							{/each}
						</linearGradient>
					</defs>
					<rect width={legendW} height="10" rx="2" fill="url(#{uid}-grad)" />
					{#each legendTicks as t (t)}
						{@const lx = hm.log
							? ((Math.log(t) - Math.log(hm.domain[0])) /
									(Math.log(hm.domain[1]) - Math.log(hm.domain[0]))) *
								legendW
							: ((t - hm.domain[0]) / (hm.domain[1] - hm.domain[0])) * legendW}
						<line x1={lx} x2={lx} y1="10" y2="14" stroke="var(--muted)" />
						<text x={lx} y="27" text-anchor="middle">{metric === 'r2' ? fmt(t, 1) : sig(t)}</text>
					{/each}
					<text x="0" y="-6">
						{metricName}{unit ? ` [${unit}]` : ''}{metric === 'r2' && hm.domain[0] === 0
							? ' (below 0 as 0)'
							: ''}
					</text>
				</g>
			</svg>
			{#if active}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{active.model} · {active.split} · {panelName}</div>
					<div>{metricName}{unit ? ` [${unit}]` : ''}: {valueText(active)}</div>
					{#if active.worse}
						<div class="m">test MAE above the train-mean dummy's</div>
					{/if}
					{#if active.fewGroups != null}
						<div class="m">{fewGroupsText(active.fewGroups)}</div>
					{/if}
					{#if active.fallback?.n}
						<div class="m">
							{fallbackText(active.fallback.n, active.fallback.coverage)}
						</div>
					{/if}
					{#if active.duplicate}
						<div class="m">{dupNote}</div>
					{:else if active.best}
						<div class="m">{hm.higherIsBetter ? 'highest' : 'lowest'} in this split</div>
					{/if}
				</Tooltip>
			{/if}
		</div>
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					<th>model</th>
					{#each hm.splits as s, j (s)}<th class="num">{splitName(s, j)}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each hm.rows as row, i (hm.models[i])}
					<tr>
						<td>{hm.models[i]}</td>
						{#each row as c (c.split)}
							<td class="num" class:dup={c.duplicate}>
								{#if c.best}<b>{valueText(c)}</b>{:else}{valueText(c)}{/if}{c.worse
									? '*'
									: ''}{c.duplicate ? ` ${meta.duplicate_mark}` : ''}
							</td>
						{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	text.cell {
		font: 11px var(--font-mono);
	}
	text.cell.best {
		font-weight: 700;
	}
	rect.worse {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 3 2;
	}
</style>
