<script lang="ts">
	import { resolve } from '$app/paths';
	import DotPanel from '$lib/components/charts/DotPanel.svelte';
	import ScatterPanel from '$lib/components/charts/ScatterPanel.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import Segmented from '$lib/components/Segmented.svelte';
	import SplitDatasetLegend from '$lib/components/SplitDatasetLegend.svelte';
	import {
		DIAGNOSTIC_AXES,
		SPLIT_STAT_COLUMNS,
		splitModels,
		type DiagnosticKey,
		type ScatterPoint
	} from '$lib/detail';
	import {
		colorOf,
		FEW_GROUPS_MARK,
		fewGroups,
		fewGroupsText,
		fmt,
		fmtRatio,
		oodSplits
	} from '$lib/transforms';

	// One split type (DESIGN.md §4): per-model results on it, its diagnostics per task, the
	// degradation of every (task, split) cell against a split diagnostic with this split's cells
	// highlighted (Figs 6, S5), and the held-out groups per task.
	let { data } = $props();
	const { meta, split, models, bySplit, tasks, held, cells, spearman } = $derived(data);
	const ood = $derived(split.name !== 'random');
	const few = (dataset: string) => fewGroups(meta, dataset, split.name);
	const anyFew = $derived(meta.few_groups.some((c) => c.split === split.name));

	type Metric = 'degradation' | 'nmae' | 'r2';
	let chosen = $state<Metric>('degradation');
	const metric = $derived<Metric>(!ood && chosen === 'degradation' ? 'nmae' : chosen);
	$effect(() => {
		if (!ood && chosen === 'degradation') chosen = 'nmae';
	});
	const points = $derived(splitModels(bySplit, models, meta, split.name, metric));
	const axisLabel = $derived(
		{
			degradation: 'degradation (geometric mean)',
			nmae: 'nMAE (mean)',
			r2: 'R² (median)'
		}[metric]
	);
	const dotTakeaway = $derived.by(() => {
		if (!points.length) return '';
		const better =
			metric === 'r2' ? (a: number, b: number) => a > b : (a: number, b: number) => a < b;
		const best = points.reduce((a, b) => (better(b.value, a.value) ? b : a));
		const worst = points.reduce((a, b) => (better(a.value, b.value) ? b : a));
		const f = (v: number) =>
			metric === 'degradation' ? fmtRatio(v) : fmt(v, metric === 'r2' ? 2 : 3);
		return `On ${split.name}, ${axisLabel.split(' (')[0]} ranges from ${f(best.value)} (${best.cat}) to ${f(worst.value)} (${worst.cat}) over models.`;
	});

	let diagKey = $state<DiagnosticKey>('test_val_ratio');
	const axis = $derived(DIAGNOSTIC_AXES.find((a) => a.key === diagKey)!);
	const scatter = $derived<ScatterPoint[]>(
		cells.flatMap((c) => {
			const xv = c[diagKey];
			if (xv == null || (axis.log && xv <= 0)) return [];
			return [
				{
					key: `${c.dataset}/${c.split}`,
					x: xv,
					y: c.value,
					ylo: c.lo,
					yhi: c.hi,
					color: colorOf(meta.colors.splits, c.split),
					marker: meta.markers[c.dataset] ?? 'o',
					dim: c.split !== split.name,
					head: `${c.dataset} · ${c.split}`,
					lines: [
						`degradation ${fmtRatio(c.value)} (models ${fmt(c.lo, 2)}–${fmt(c.hi, 2)})`,
						`${axis.label}: ${fmt(xv, 3)}`
					],
					row: [c.dataset, c.split, fmt(xv, 3), fmtRatio(c.value)]
				}
			];
		})
	);
	const statText = (k: string, v: number | null) =>
		v == null
			? '–'
			: k.startsWith('n_')
				? v.toLocaleString('en-US')
				: fmt(v, k.endsWith('fraction') ? 3 : 2);
</script>

<PageIntro
	title={split.label}
	back={{ href: resolve('/splits'), label: 'All splits' }}
	lead="Split {split.name}. Held out from training: {split.holds_out.charAt(0).toLowerCase() +
		split.holds_out.slice(1)}.{ood && split.difficulty != null
		? ` Degradation, geometric mean over models: ${fmtRatio(split.difficulty)} over ${split.datasets.length} tasks${split.datasets.length < meta.order.datasets.length ? ` (${meta.order.datasets.filter((d) => !split.datasets.includes(d)).join(', ')} excluded as a duplicate)` : ''}.`
		: ''}"
/>

<div class="stack">
	<DotPanel
		id="models"
		title="Models on {split.name}"
		sub="Each model's {axisLabel} over the tasks with the 95 % bootstrap CI"
		cats={points.map((p) => p.cat)}
		series={[{ name: split.name, color: colorOf(meta.colors.splits, split.name), points }]}
		catColors={meta.colors.models}
		{meta}
		log={metric === 'degradation'}
		floor={metric === 'r2' ? 0 : undefined}
		{axisLabel}
		takeaway={dotTakeaway}
		notes={meta.duplicates
			.filter((d) => d.split === split.name)
			.map((d) => `${d.note}; excluded from these aggregates.`)}
	>
		{#snippet controls()}
			<Segmented
				label="Metric"
				bind:value={chosen}
				options={[
					{ value: 'degradation', label: 'Degradation' },
					{ value: 'nmae', label: 'nMAE' },
					{ value: 'r2', label: 'R²' }
				]}
				disabled={ood ? [] : ['degradation']}
			/>
		{/snippet}
	</DotPanel>

	<section class="panel" aria-labelledby="diag-title">
		<h2 id="diag-title">Split diagnostics per task</h2>
		<p class="psub">
			Model-free properties of each task's {split.name} holdout{ood
				? ', and the degradation of its cell (geometric mean over models, range over models)'
				: ''}
		</p>
		<div class="scroll">
			<table class="data">
				<thead>
					<tr>
						<th>Task</th>
						{#each SPLIT_STAT_COLUMNS as [k, label] (k)}<th class="num">{label}</th>{/each}
						{#if ood}
							<th class="num">distance ratio</th>
							<th class="num">degradation</th>
						{/if}
					</tr>
				</thead>
				<tbody>
					{#each tasks as t (t.dataset)}
						<tr class:dup={t.duplicate_of}>
							<td>
								<a href={resolve('/datasets/[name]', { name: t.dataset })}>
									{t.dataset}
								</a>{t.duplicate_of ? ` ${meta.duplicate_mark}` : ''}{#if few(t.dataset) != null}
									<span class="badge" title={fewGroupsText(few(t.dataset)!)}>
										{FEW_GROUPS_MARK}
									</span>
								{/if}
							</td>
							{#each SPLIT_STAT_COLUMNS as [k] (k)}
								<td class="num">{statText(k, t.stats[k] ?? null)}</td>
							{/each}
							{#if ood}
								<td class="num">{fmt(t.distance, 2)}</td>
								<td class="num">
									{fmtRatio(t.degradation)}{t.degradationRange
										? ` (${fmt(t.degradationRange[0], 2)}–${fmt(t.degradationRange[1], 2)})`
										: ''}
								</td>
							{/if}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="note">
			Target shift: Wasserstein-1 distance between the train and test target distributions ÷ the
			task's MAD. Unseen element: share of test materials with an element absent from train. Rarest
			element: train frequency of each test material's rarest element, mean over the test set.
			Distance ratio: Magpie k-NN distance of the test set to train ÷ that of the validation set (1
			= as close as the in-distribution validation set).
		</p>
		{#each meta.duplicates.filter((d) => d.split === split.name) as d (d.dataset)}
			<p class="note">{d.note}; excluded from every aggregate.</p>
		{/each}
		{#if anyFew}
			<p class="note">
				{FEW_GROUPS_MARK} at most {meta.few_groups_max} held-out groups: the CI covers material sampling
				only, not which group was held out.
			</p>
		{/if}
	</section>

	{#if ood}
		<ScatterPanel
			id="diagnostic"
			title="Degradation vs split diagnostic"
			sub="Every (task, OOD split) cell: degradation, geometric mean over models (bar: range over models); {split.name} highlighted"
			points={scatter}
			{meta}
			xLabel={axis.label}
			yLabel="degradation"
			xLog={axis.log}
			yLog
			ratioY
			columns={['task', 'split', axis.label, 'degradation']}
			takeaway="Spearman ρ over all cells: {fmt(
				spearman[diagKey],
				2
			)} (no p-value: the cells share tasks, splits and models)."
		>
			{#snippet controls()}
				<Segmented
					label="Diagnostic"
					bind:value={diagKey}
					options={[
						{ value: 'test_val_ratio', label: 'Distance ratio' },
						{ value: 'target_w1_mad', label: 'Target shift' },
						{ value: 'test_rarest_element_train_fraction', label: 'Rarest element' }
					]}
				/>
			{/snippet}
			{#snippet legend()}
				<SplitDatasetLegend {meta} splits={oodSplits(meta)} datasets={meta.order.datasets} />
			{/snippet}
		</ScatterPanel>

		<section class="panel" aria-labelledby="held-title">
			<h2 id="held-title">Held-out groups</h2>
			<p class="psub">
				The groups whose materials form each task's {split.name} test set, largest first, with their number
				of test materials
			</p>
			{#each held as h (h.dataset)}
				<details>
					<summary>
						<b>{h.dataset}</b>
						<span class="muted">
							{h.n_groups} group{h.n_groups === 1 ? '' : 's'} · {h.n_test.toLocaleString('en-US')} test
							materials
						</span>
						{#if few(h.dataset) != null}
							<span class="badge">{FEW_GROUPS_MARK} {fewGroupsText(few(h.dataset)!)}</span>
						{/if}
					</summary>
					<ul class="groups">
						{#each h.groups as [g, n] (g)}
							<li><span>{g}</span><span class="mono">{n}</span></li>
						{/each}
					</ul>
					{#if h.n_groups > h.groups.length}
						<p class="note">and {h.n_groups - h.groups.length} smaller groups</p>
					{/if}
				</details>
			{/each}
		</section>
	{/if}
</div>

<style>
	.stack {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 20px;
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
	tr.dup td {
		color: var(--muted);
	}
	.badge {
		margin-left: 6px;
		padding: 0 6px;
		border: 1px solid var(--line);
		border-radius: 999px;
		background: var(--surface-2);
		color: var(--ink-2);
		font-size: 12px;
	}
	details {
		padding: 8px 0;
		border-top: 1px solid var(--line);
	}
	summary {
		cursor: pointer;
	}
	.muted {
		margin-left: 8px;
		color: var(--muted);
		font-size: 14px;
	}
	.groups {
		display: flex;
		flex-wrap: wrap;
		gap: 6px;
		margin: 10px 0 0;
		padding: 0;
		list-style: none;
	}
	.groups li {
		display: inline-flex;
		gap: 6px;
		padding: 2px 8px;
		border: 1px solid var(--line);
		border-radius: 999px;
		background: var(--surface-2);
		font-size: 13px;
	}
	.groups .mono {
		color: var(--muted);
		font-size: 12px;
	}
</style>
