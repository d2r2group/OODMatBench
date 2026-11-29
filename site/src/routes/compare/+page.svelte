<script lang="ts">
	import { replaceState } from '$app/navigation';
	import { resolve } from '$app/paths';
	import ChartPanel from '$lib/components/ChartPanel.svelte';
	import DotPanel from '$lib/components/charts/DotPanel.svelte';
	import ParityGrid from '$lib/components/charts/ParityGrid.svelte';
	import InputBadge from '$lib/components/InputBadge.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import Segmented from '$lib/components/Segmented.svelte';
	import { modelOrder } from '$lib/charts';
	import {
		COMPARE_MAX,
		COMPARE_MIN,
		compareSeries,
		pairDifferences,
		parseSelection,
		type ParityItem
	} from '$lib/detail';
	import { colorOf, fmt, fmtCi, isDuplicate, unitLabel } from '$lib/transforms';
	import type { ParityFile, ParityPanel } from '$lib/types';

	// Compare 2–4 models (DESIGN.md §4): per-split values with CIs, the paired bootstrap
	// differences of the headline, and parity plots side by side. The selection is kept in the
	// URL (`?models=a,b`); other models' parity panels are fetched from /data/parity/<model>.json.
	let { data } = $props();
	const { meta, models, bySplit, differences, datasets, mae, parityDefault } = $derived(data);
	const order = $derived(modelOrder(models, meta));

	let selected = $state<string[]>([]);
	let ready = $state(false);
	const chosen = $derived(ready ? selected : data.selected);

	// Read the URL once in the browser (prerendered pages have no query); toggling writes it back.
	$effect(() => {
		if (ready) return;
		selected = parseSelection(
			new URLSearchParams(window.location.search).get('models'),
			order,
			data.selected
		);
		ready = true;
	});

	function toggle(name: string) {
		const has = chosen.includes(name);
		if (has && chosen.length <= COMPARE_MIN) return;
		if (!has && chosen.length >= COMPARE_MAX) return;
		const next = has ? chosen.filter((m) => m !== name) : [...chosen, name];
		selected = order.filter((m) => next.includes(m));
		ready = true;
		replaceState(`?models=${selected.join(',')}`, {});
	}

	type Metric = 'nmae' | 'degradation' | 'r2';
	let metric = $state<Metric>('nmae');
	const dots = $derived(compareSeries(bySplit, meta, chosen, metric));
	const axisLabel = $derived(
		{ degradation: 'degradation (geometric mean)', nmae: 'nMAE (mean)', r2: 'R² (median)' }[metric]
	);
	const pairs = $derived(pairDifferences(differences, chosen));

	// Parity: the default task/split panels come with the page; others are fetched on demand.
	let task = $state('');
	let split = $state('');
	const parityTask = $derived(task || parityDefault.task);
	const paritySplit = $derived(split || parityDefault.split);
	const cache = new Map<string, ParityFile>();
	let fetched = $state<Record<string, ParityFile>>({});
	let failed = $state<string[]>([]);
	$effect(() => {
		const isDefault = parityTask === parityDefault.task && paritySplit === parityDefault.split;
		for (const m of chosen) {
			if (cache.has(m) || (isDefault && m in parityDefault.panels)) continue;
			cache.set(m, {});
			fetch(resolve('/data/parity/[model].json', { model: m }))
				.then((r) => (r.ok ? (r.json() as Promise<ParityFile>) : Promise.reject(r.status)))
				.then((file) => {
					cache.set(m, file);
					fetched = { ...fetched, [m]: file };
				})
				.catch(() => {
					cache.delete(m);
					failed = [...failed, m];
				});
		}
	});
	const panelOf = (m: string): ParityPanel | undefined =>
		fetched[m]?.[parityTask]?.[paritySplit] ??
		(parityTask === parityDefault.task && paritySplit === parityDefault.split
			? parityDefault.panels[m]
			: undefined);
	const parityItems = $derived<ParityItem[]>(
		chosen.map((m) => ({
			key: m,
			title: m,
			panel: panelOf(m),
			mae:
				mae.find((r) => r.model === m && r.dataset === parityTask && r.split === paritySplit)
					?.mae ?? null,
			duplicate: isDuplicate(meta, parityTask, paritySplit),
			source: { dataset: parityTask, model: m, split: paritySplit }
		}))
	);
	const unit = $derived(unitLabel(datasets.find((d) => d.name === parityTask)?.unit ?? ''));
	const loading = $derived(
		chosen.filter((m) => !panelOf(m) && !failed.includes(m) && fetched[m] === undefined)
	);
</script>

<PageIntro
	title="Compare"
	lead="Pick {COMPARE_MIN} to {COMPARE_MAX} models: their results per split with CIs, the paired bootstrap difference of their headline scores, and their parity plots side by side."
/>

<section class="panel picker" aria-labelledby="pick-title">
	<h2 id="pick-title">Models</h2>
	<div class="chips" role="group" aria-label="Models to compare">
		{#each order as name (name)}
			{@const m = models.find((x) => x.name === name)}
			{@const on = chosen.includes(name)}
			<button
				type="button"
				aria-pressed={on}
				disabled={(!on && chosen.length >= COMPARE_MAX) || (on && chosen.length <= COMPARE_MIN)}
				onclick={() => toggle(name)}
			>
				<span class="dot" style:background={colorOf(meta.colors.models, name)}></span>
				{name}{#if m}<InputBadge input={m.input} />{/if}
			</button>
		{/each}
	</div>
	<p class="note">
		{chosen.length} selected ({COMPARE_MIN}–{COMPARE_MAX}). The selection is part of the URL, so a
		comparison can be shared.
	</p>
</section>

<div class="stack">
	<DotPanel
		id="per-split"
		title="Per split"
		sub="{axisLabel} over the tasks with 95 % bootstrap CIs"
		cats={dots.cats}
		series={dots.series}
		{meta}
		log={metric === 'degradation'}
		floor={metric === 'r2' ? 0 : undefined}
		{axisLabel}
		notes={meta.duplicates.map((d) => `${d.note}; excluded.`)}
	>
		{#snippet controls()}
			<Segmented
				label="Metric"
				bind:value={metric}
				options={[
					{ value: 'nmae', label: 'nMAE' },
					{ value: 'degradation', label: 'Degradation' },
					{ value: 'r2', label: 'R²' }
				]}
			/>
		{/snippet}
	</DotPanel>

	<section class="panel" aria-labelledby="diff-title">
		<h2 id="diff-title">Headline differences</h2>
		<p class="psub">
			OOD nMAE of the first model minus the second, paired bootstrap over the held-out groups (95 %
			CI); negative = the first model is more accurate
		</p>
		<div class="scroll">
			<table class="data">
				<thead>
					<tr>
						<th>pair</th>
						<th class="num">difference [95 % CI]</th>
						<th
							class="num"
							title="share of bootstrap resamples in which the first model's OOD nMAE is at least the second's"
						>
							P(first ≥ second)
						</th>
						<th>resolved at 95 %</th>
					</tr>
				</thead>
				<tbody>
					{#each pairs as d (d.model + d.vs)}
						{@const resolved = d.ci[0] != null && d.ci[1] != null && (d.ci[0] > 0 || d.ci[1] < 0)}
						<tr>
							<td>{d.model} − {d.vs}</td>
							<td class="num">{fmtCi(d.estimate, d.ci)}</td>
							<td class="num">{fmt(d.p, 3)}</td>
							<td>{resolved ? 'yes' : 'no: CI includes 0'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</section>

	<ChartPanel
		id="parity"
		title="Parity"
		sub="True vs predicted test values of each selected model on {parityTask}, {paritySplit} split"
		notes={[
			...meta.duplicates
				.filter((d) => d.dataset === parityTask && d.split === paritySplit)
				.map((d) => `${d.note}.`),
			...(failed.length ? [`Could not load the panels of ${failed.join(', ')}.`] : [])
		]}
	>
		{#snippet controls()}
			<label class="select">
				<span>Task</span>
				<select value={parityTask} onchange={(e) => (task = e.currentTarget.value)}>
					{#each meta.order.datasets as d (d)}
						<option value={d}>{d}</option>
					{/each}
				</select>
			</label>
			<label class="select">
				<span>Split</span>
				<select value={paritySplit} onchange={(e) => (split = e.currentTarget.value)}>
					{#each meta.order.splits as s (s)}
						<option value={s}>{s}</option>
					{/each}
				</select>
			</label>
		{/snippet}
		{#snippet chart()}
			<ParityGrid items={parityItems} {unit} />
			{#if loading.length}<p class="note">Loading {loading.join(', ')} …</p>{/if}
		{/snippet}
		{#snippet table()}
			<table class="data">
				<thead>
					<tr>
						<th>model</th>
						<th class="num">test materials</th>
						<th class="num">outside the axes</th>
						<th class="num">MAE [{unit}]</th>
					</tr>
				</thead>
				<tbody>
					{#each parityItems as it (it.key)}
						<tr>
							<td>{it.title}</td>
							<td class="num">{it.panel?.n_test ?? '–'}</td>
							<td class="num">{it.panel?.n_outside ?? '–'}</td>
							<td class="num">{fmt(it.mae, 4)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{/snippet}
	</ChartPanel>
</div>

<style>
	.stack {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 20px;
		margin-top: 20px;
	}
	h2 {
		margin: 0;
		font-size: 18px;
		font-weight: 600;
	}
	.psub {
		margin: 2px 0 12px;
		color: var(--muted);
		font-size: 14px;
	}
	.scroll {
		overflow-x: auto;
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		margin-top: 12px;
	}
	.chips button {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 6px 12px;
		border: 1px solid var(--line);
		border-radius: 999px;
		background: var(--surface);
		color: var(--ink-2);
		font: 500 14px var(--font-text);
		cursor: pointer;
	}
	.chips button[aria-pressed='true'] {
		border-color: var(--accent);
		background: var(--accent-soft);
		color: var(--ink);
	}
	.chips button:disabled {
		opacity: 0.55;
		cursor: not-allowed;
	}
</style>
