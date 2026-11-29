<script lang="ts">
	import { resolve } from '$app/paths';
	import { RELEASE } from '$lib/release';
	import ChartPanel from '$lib/components/ChartPanel.svelte';
	import DotPanel from '$lib/components/charts/DotPanel.svelte';
	import ParityGrid from '$lib/components/charts/ParityGrid.svelte';
	import PeriodicTable from '$lib/components/charts/PeriodicTable.svelte';
	import ScatterPanel from '$lib/components/charts/ScatterPanel.svelte';
	import InputBadge from '$lib/components/InputBadge.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import StatusBadges from '$lib/components/StatusBadges.svelte';
	import Segmented from '$lib/components/Segmented.svelte';
	import SplitDatasetLegend from '$lib/components/SplitDatasetLegend.svelte';
	import {
		coverageText,
		elementCells,
		fmtDuration,
		fmtParams,
		modelSplits,
		type ScatterPoint
	} from '$lib/detail';
	import {
		CI_SCOPE,
		colorOf,
		fmt,
		fmtCi,
		fmtRatio,
		fmtRatioCi,
		isDuplicate,
		oodSplits,
		rankLabel,
		unitLabel
	} from '$lib/transforms';

	// One model (DESIGN.md §3, §4): the Matbench-style metadata card, then its results per split
	// (Fig. S3), overfit gap (S1), Matbench comparison (S2), val vs test (S6), parity (S7) and
	// per-element error maps (S8).
	let { data } = $props();
	const {
		meta,
		summary: s,
		card,
		poolSize,
		datasets,
		bySplit,
		mae,
		overfit,
		matbench,
		matbenchRatios,
		valTest,
		parity,
		elements,
		held
	} = $derived(data);
	const splitColors = $derived(meta.colors.splits);
	const modelColor = $derived(colorOf(meta.colors.models, s.name));

	// (S3) per split
	type Metric = 'degradation' | 'nmae' | 'r2';
	let metric = $state<Metric>('degradation');
	const splitPoints = $derived(modelSplits(bySplit, meta, s.name, metric));
	const splitLabel = $derived(
		{ degradation: 'degradation (geometric mean)', nmae: 'nMAE (mean)', r2: 'R² (median)' }[metric]
	);
	const splitTakeaway = $derived.by(() => {
		const deg = modelSplits(bySplit, meta, s.name, 'degradation');
		if (!deg.length) return '';
		const lo = deg.reduce((a, b) => (b.value < a.value ? b : a));
		const hi = deg.reduce((a, b) => (b.value > a.value ? b : a));
		return `${s.name}'s error grows least on ${lo.cat} (${fmtRatio(lo.value)}) and most on ${hi.cat} (${fmtRatio(hi.value)}).`;
	});

	// (S1) overfit gap
	const overfitPoints = $derived<ScatterPoint[]>(
		overfit.runs.map((r) => ({
			key: `${r.dataset}/${r.split}`,
			x: r.train,
			y: r.test,
			color: colorOf(splitColors, r.split),
			marker: meta.markers[r.dataset] ?? 'o',
			open: r.source === 'reported',
			head: `${r.dataset} · ${r.split}`,
			lines: [
				`train nMAE ${fmt(r.train)} · test nMAE ${fmt(r.test)}`,
				`test / train ${fmtRatio(r.ratio)}`
			],
			row: [r.dataset, r.split, fmt(r.train), fmt(r.test), fmtRatio(r.ratio)]
		}))
	);
	const overfitTakeaway = $derived(
		overfit.random != null && overfit.ood != null
			? `Test / train MAE, geometric mean over runs: ${fmtRatio(overfit.random)} on random (ordinary overfitting) and ${fmtRatio(overfit.ood)} on the OOD splits.`
			: ''
	);

	// (S2) Matbench comparison
	const reference = $derived(card.matbench.reference);
	// Card rows: the training settings in a fixed order (then any others), the other config keys
	// after the four of the paper's table, and where the training code is.
	const TRAINING_ORDER = [
		'loss',
		'target_scaling',
		'optimizer',
		'learning_rate',
		'epochs',
		'batch_size'
	];
	const CONFIG_SHOWN = ['representation', 'architecture', 'training', 'selection'];
	const label = (k: string) => k.replaceAll('_', ' ');
	const trainingRows = $derived(
		Object.entries(card.config.training)
			.filter((e): e is [string, string | number] => e[1] != null)
			.sort(([a], [b]) => {
				const rank = (k: string) => (TRAINING_ORDER.includes(k) ? TRAINING_ORDER.indexOf(k) : 99);
				return rank(a) - rank(b);
			})
			.map(([k, v]) => [label(k), String(v)])
	);
	const configExtra = $derived(
		Object.entries(card.config)
			.filter(([k]) => !CONFIG_SHOWN.includes(k))
			.map(([k, v]) => [label(k), String(v)])
	);
	const trainingData = $derived.by(() => {
		const { external_data, declaration } = card.training_data;
		if (external_data) return `external data: ${declaration}`;
		return declaration === 'none'
			? "each split's train and val sets only"
			: `each split's train and val sets, plus ${declaration}`;
	});
	const trainingCode = $derived.by(() => {
		const c = card.training_code;
		if (!c) return null;
		const zenodo = /^10\.5281\/zenodo\.\d+$/.test(c.location);
		const repo = RELEASE.repoUrl?.replace(/\/$/, '');
		return {
			label: zenodo ? `doi:${c.location}` : c.location,
			href: zenodo
				? `https://doi.org/${c.location}`
				: repo
					? `${repo}/tree/main/${c.location}`
					: null,
			notes: c.notes
		};
	});
	const verifiedDetail = $derived(
		card.verified
			? `${card.verified.cells === 'all' ? 'all cells' : `${card.verified.cells.length} cells`} rerun, max |Δŷ| ${card.verified.max_abs_delta}`
			: ''
	);
	const matbenchTakeaway = $derived.by(() => {
		if (!matbenchRatios.length) return '';
		const lo = Math.min(...matbenchRatios.map((p) => p.value));
		const hi = Math.max(...matbenchRatios.map((p) => p.value));
		return `Our random-split MAE is ${fmtRatio(lo)} to ${fmtRatio(hi)} the published Matbench MAE across tasks.`;
	});
	// What makes the comparison not like-for-like: training share, unused validation set, and this
	// model's deviations from its entry (metadata.yml `matbench.deviations`).
	const matbenchBiases = $derived([
		'Not like-for-like: Matbench is 5-fold CV of the full task, training on 80 % of it; ours is one 70/10/20 holdout with the settings on the card, training on 70 %.',
		...(/validation unused/.test(card.config.selection)
			? [
					`${s.name} does not use the validation set, so it trains on 70 % of each task where its Matbench entry used 80 %.`
				]
			: []),
		...(card.matbench.deviations !== 'none'
			? [`Our runs deviate from the entry: ${card.matbench.deviations}.`]
			: [])
	]);
	const matbenchNote = $derived.by(() => {
		const byTask = Object.fromEntries(matbench.map((r) => [r.dataset, r]));
		return matbenchRatios.map((p) => {
			const r = byTask[p.cat];
			const pub = r?.published_mae;
			const ours = r?.mae;
			return {
				...p,
				note:
					typeof pub === 'number' && typeof ours === 'number'
						? `ours ${fmt(ours, 4)} vs published ${fmt(pub, 4)} ${unitLabel(String(r?.unit ?? ''))}`
						: undefined
			};
		});
	});

	// (S6) val vs test
	const valTestPoints = $derived<ScatterPoint[]>(
		valTest.runs.map((r) => ({
			key: `${r.dataset}/${r.split}`,
			x: r.val,
			y: r.test,
			color: colorOf(splitColors, r.split),
			marker: meta.markers[r.dataset] ?? 'o',
			head: `${r.dataset} · ${r.split}`,
			lines: [
				`val nMAE ${fmt(r.val)} · test nMAE ${fmt(r.test)}`,
				`test / val ${fmtRatio(r.ratio)}`
			],
			row: [r.dataset, r.split, fmt(r.val), fmt(r.test), fmtRatio(r.ratio)]
		}))
	);
	const valTestTakeaway = $derived.by(() => {
		const rnd = valTest.ratio.random;
		const ood = oodSplits(meta).filter((x) => valTest.ratio[x] != null);
		if (rnd == null || !ood.length) return '';
		const hi = ood.reduce((a, b) => ((valTest.ratio[b] ?? 0) > (valTest.ratio[a] ?? 0) ? b : a));
		const hiRatio = valTest.ratio[hi] ?? rnd;
		const base = `Test / val MAE, geometric mean over tasks: ${fmtRatio(rnd)} on random, up to ${fmtRatio(hiRatio)} on ${hi}`;
		return hiRatio > rnd
			? `${base}: the in-distribution validation error understates the OOD test error.`
			: `${base}.`;
	});

	// (S7) parity
	const taskNames = $derived(meta.order.datasets.filter((d) => parity[d]));
	let parityPick = $state('');
	const parityTask = $derived(taskNames.includes(parityPick) ? parityPick : (taskNames[0] ?? ''));
	const parityItems = $derived(
		meta.order.splits.map((split) => ({
			key: split,
			title: split,
			panel: parity[parityTask]?.[split],
			mae: mae.find((r) => r.dataset === parityTask && r.split === split)?.mae ?? null,
			duplicate: isDuplicate(meta, parityTask, split),
			source: { dataset: parityTask, model: s.name, split }
		}))
	);
	const parityUnit = $derived(unitLabel(datasets.find((d) => d.name === parityTask)?.unit ?? ''));

	// (S8) element maps: default the task with most elements (as Fig. S8)
	const elementTasks = $derived(meta.order.datasets.filter((d) => elements[d]));
	const widest = $derived(
		elementTasks.reduce(
			(a, b) =>
				Object.keys(elements[b]?.random ?? {}).length >
				Object.keys(elements[a]?.random ?? {}).length
					? b
					: a,
			elementTasks[0] ?? ''
		)
	);
	let elementPick = $state('');
	let elementSplit = $state('random');
	const elementTask = $derived(elementTasks.includes(elementPick) ? elementPick : widest);
</script>

<PageIntro
	title={s.name}
	lead={card.description}
	back={{ href: resolve('/models'), label: 'All models' }}
/>

<div class="stack">
	<section class="panel card" aria-labelledby="card-title">
		<h2 id="card-title">Model card</h2>
		<div class="cols">
			<dl class="headline">
				<dt>input</dt>
				<dd>
					<InputBadge input={s.input} />
					{s.input}<StatusBadges verified={s.verified} external={s.external_data} />
				</dd>
				<dt>headline rank</dt>
				<dd class="mono" title="95 % rank interval {s.rank_ci[0]}–{s.rank_ci[1]}">
					{rankLabel(s.rank, s.rank_ci)} of {poolSize}{s.external_data
						? ' (external training data)'
						: ''}
				</dd>
				<dt>OOD nMAE</dt>
				<dd class="mono">{fmtCi(s.ood_nmae, s.ci.ood_nmae)}</dd>
				<dt>random nMAE</dt>
				<dd class="mono">{fmtCi(s.random_nmae, s.ci.random_nmae)}</dd>
				<dt>degradation</dt>
				<dd class="mono">{fmtRatioCi(s.degradation, s.ci.degradation)}</dd>
				<dt>OOD R² (median)</dt>
				<dd class="mono">{fmtCi(s.ood_r2, s.ci.ood_r2, 2)}</dd>
				<dt>parameters</dt>
				<dd class="mono">{fmtParams(card.n_params)}</dd>
			</dl>
			<dl class="meta">
				<dt>added by</dt>
				<dd>
					{#each card.submitted_by as a, i (a.name)}{i ? ', ' : ''}{#if a.orcid}<a
								href="https://orcid.org/{a.orcid}"
								target="_blank"
								rel="noopener noreferrer"
							>
								{a.name}
							</a>{:else}{a.name}{/if}{/each}
				</dd>
				<dt>paper</dt>
				<dd>
					{#if card.paper}<a
							href="https://doi.org/{card.paper}"
							target="_blank"
							rel="noopener noreferrer"
						>
							doi:{card.paper}
						</a>{:else}none{/if}
				</dd>
				<dt>original model code</dt>
				<dd>
					{#if card.model_code}<a href={card.model_code} target="_blank" rel="noopener noreferrer">
							{card.model_code.replace(/^https?:\/\//, '')}
						</a>{:else}not available{/if}
				</dd>
				<dt>license</dt>
				<dd>{card.license}</dd>
				<dt>representation</dt>
				<dd>{card.config.representation}</dd>
				<dt>architecture</dt>
				<dd>{card.config.architecture}</dd>
				<dt>training</dt>
				<dd>
					<dl class="sub">
						{#each trainingRows as [k, v] (k)}
							<dt>{k}</dt>
							<dd>{v}</dd>
						{/each}
					</dl>
				</dd>
				<dt>selection</dt>
				<dd>{card.config.selection}</dd>
				{#each configExtra as [k, v] (k)}
					<dt>{k}</dt>
					<dd>{v}</dd>
				{/each}
				<dt>training data</dt>
				<dd>{trainingData}</dd>
				<dt>tuning</dt>
				<dd>{card.tuning}</dd>
				<dt>Matbench reference</dt>
				<dd>
					{reference ?? 'none'}{card.matbench.deviations !== 'none'
						? `; deviations: ${card.matbench.deviations}`
						: '; no deviations'}
				</dd>
				<dt>training code</dt>
				<dd>
					{#if !trainingCode}not public{:else}{#if trainingCode.href}<a
								href={trainingCode.href}
								target="_blank"
								rel="noopener noreferrer"
							>
								{trainingCode.label}
							</a>{:else}<code>{trainingCode.label}</code> in the repository{/if}{trainingCode.notes
							? `; ${trainingCode.notes}`
							: ''}{/if}
				</dd>
				<dt>hardware</dt>
				<dd>{card.hardware}</dd>
				<dt>training time</dt>
				<dd>
					{card.train_time_s == null
						? 'not recorded'
						: `${fmtDuration(card.train_time_s)} in total over ${card.n_runs_timed} of ${card.n_runs} runs`}
				</dd>
				<dt>runs per cell</dt>
				<dd>
					1: one training run (one seed) per task and split, so retraining noise is not in the CIs (<a
						href="{resolve('/about')}#uncertainty"
					>
						how large it is
					</a>)
				</dd>
				<dt>predictions</dt>
				<dd>{card.date}</dd>
				<dt>coverage</dt>
				<dd>{coverageText(card)}</dd>
				<dt>verified</dt>
				<dd>
					{#if card.verified}<span class="check" aria-hidden="true">✓</span>
						<span title={verifiedDetail}>{card.verified.note}</span>
						<span class="by">({card.verified.by}, {card.verified.date})</span>{:else}not verified:
						no maintainer has rerun its code yet{/if}
				</dd>
			</dl>
		</div>
		<p class="note">
			{CI_SCOPE} (<a href="{resolve('/about')}#cis">details</a>)
			<a href={resolve('/compare') + `?models=${s.name}`}> Compare with other models </a>.
		</p>
	</section>

	<DotPanel
		id="splits"
		title="Results per split"
		sub="{splitLabel} over the tasks with the 95 % bootstrap CI"
		cats={splitPoints.map((p) => p.cat)}
		series={[{ name: s.name, color: modelColor, points: splitPoints }]}
		catColors={splitColors}
		{meta}
		log={metric === 'degradation'}
		floor={metric === 'r2' ? 0 : undefined}
		axisLabel={splitLabel}
		takeaway={splitTakeaway}
		notes={meta.duplicates.map((d) => `${d.note}; excluded.`)}
	>
		{#snippet controls()}
			<Segmented
				label="Metric"
				bind:value={metric}
				options={[
					{ value: 'degradation', label: 'Degradation' },
					{ value: 'nmae', label: 'nMAE' },
					{ value: 'r2', label: 'R²' }
				]}
			/>
		{/snippet}
	</DotPanel>

	<div class="pair">
		<ScatterPanel
			id="overfit"
			title="Train vs test error"
			sub="Every run: train vs test nMAE, y = x dashed{overfit.source === 'reported'
				? '; open: train metrics as reported by the authors'
				: ''}"
			points={overfitPoints}
			{meta}
			xLabel="train nMAE"
			yLabel="test nMAE"
			xLog
			yLog
			diagonal
			columns={['task', 'split', 'train nMAE', 'test nMAE', 'test / train']}
			takeaway={overfitTakeaway}
			notes={['No CIs: train sets are not resampled.']}
		>
			{#snippet legend()}
				<SplitDatasetLegend {meta} splits={meta.order.splits} datasets={meta.order.datasets} />
			{/snippet}
		</ScatterPanel>
		<ScatterPanel
			id="val-test"
			title="Validation vs test error"
			sub="Every run: in-distribution validation vs test nMAE, y = x dashed"
			points={valTestPoints}
			{meta}
			xLabel="val nMAE (ID)"
			yLabel="test nMAE"
			xLog
			yLog
			diagonal
			columns={['task', 'split', 'val nMAE', 'test nMAE', 'test / val']}
			takeaway={valTestTakeaway}
			notes={['Validation sets are random in every split; no CIs (not resampled).']}
		>
			{#snippet legend()}
				<SplitDatasetLegend {meta} splits={meta.order.splits} datasets={meta.order.datasets} />
			{/snippet}
		</ScatterPanel>
	</div>

	{#if matbenchRatios.length}
		<DotPanel
			id="matbench"
			title="Matbench comparison"
			sub="Our random-split test MAE / the published Matbench v0.1 MAE of {reference ??
				'the reference'} per task, with our 95 % CI ÷ the published mean"
			cats={matbenchNote.map((p) => p.cat)}
			series={[{ name: s.name, color: modelColor, points: matbenchNote }]}
			{meta}
			log
			axisLabel="ours / published MAE"
			takeaway={matbenchTakeaway}
			notes={matbenchBiases}
		/>
	{/if}

	<ChartPanel
		id="parity"
		title="Parity"
		sub="True vs predicted test values on {parityTask}, every split"
		notes={meta.duplicates.filter((d) => d.dataset === parityTask).map((d) => `${d.note}.`)}
	>
		{#snippet controls()}
			<label class="select">
				<span>Task</span>
				<select value={parityTask} onchange={(e) => (parityPick = e.currentTarget.value)}>
					{#each taskNames as d (d)}<option value={d}>
							{d}
						</option>{/each}
				</select>
			</label>
		{/snippet}
		{#snippet chart()}
			<ParityGrid items={parityItems} unit={parityUnit} />
		{/snippet}
		{#snippet table()}
			<table class="data">
				<thead>
					<tr>
						<th>split</th>
						<th class="num">test materials</th>
						<th class="num">outside the axes</th>
						<th class="num">MAE [{parityUnit}]</th>
					</tr>
				</thead>
				<tbody>
					{#each parityItems as it (it.key)}
						<tr class:dup={it.duplicate}>
							<td>{it.title}{it.duplicate ? ` ${meta.duplicate_mark}` : ''}</td>
							<td class="num">{it.panel?.n_test ?? '–'}</td>
							<td class="num">{it.panel?.n_outside ?? '–'}</td>
							<td class="num">{fmt(it.mae, 4)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{/snippet}
	</ChartPanel>

	{#if elementTask}
		<ChartPanel
			id="elements"
			title="Error per element"
			sub="{s.name} on {elementTask}: test error on the materials containing each element"
			notes={[
				'A material counts for each of its elements, so neighbouring cells are correlated. Elements with too few test materials in the split or in random are grey.'
			]}
		>
			{#snippet controls()}
				<label class="select">
					<span>Task</span>
					<select value={elementTask} onchange={(e) => (elementPick = e.currentTarget.value)}>
						{#each elementTasks as d (d)}<option value={d}>
								{d}
							</option>{/each}
					</select>
				</label>
				<label class="select">
					<span>Split</span>
					<select bind:value={elementSplit}>
						{#each meta.order.splits as x (x)}<option value={x}>{x}</option>{/each}
					</select>
				</label>
			{/snippet}
			{#snippet chart()}
				{#if elements[elementTask]}
					<PeriodicTable
						{meta}
						maps={elements[elementTask]}
						split={elementSplit}
						held={held[elementTask]?.[elementSplit] ?? []}
					/>
				{/if}
			{/snippet}
			{#snippet table()}
				{@const maps = elements[elementTask]}
				{#if maps}
					<table class="data">
						<thead>
							<tr>
								<th>element</th>
								<th class="num">{elementSplit === 'random' ? 'nMAE' : 'Δ = log2(MAE / random)'}</th>
								{#if elementSplit !== 'random'}<th class="num">ratio</th>{/if}
							</tr>
						</thead>
						<tbody>
							{#each elementCells(meta, maps, elementSplit, held[elementTask]?.[elementSplit] ?? []).filter((c) => c.value != null) as c (c.element)}
								<tr>
									<td>{c.element}{c.outlined ? ' (held out)' : ''}</td>
									<td class="num">{fmt(c.value, elementSplit === 'random' ? 3 : 2)}</td>
									{#if elementSplit !== 'random'}<td class="num">
											{fmtRatio(2 ** (c.value ?? 0))}
										</td>{/if}
								</tr>
							{/each}
						</tbody>
					</table>
				{/if}
			{/snippet}
		</ChartPanel>
	{/if}
</div>

<style>
	.stack {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 20px;
	}
	h2 {
		margin: 0 0 12px;
		font-size: 18px;
		font-weight: 600;
	}
	.cols {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1.6fr);
		gap: 24px;
	}
	dl {
		display: grid;
		grid-template-columns: auto minmax(0, 1fr);
		gap: 4px 14px;
		margin: 0;
		font-size: 14px;
	}
	dt {
		color: var(--muted);
	}
	dd {
		margin: 0;
		overflow-wrap: anywhere;
	}
	dl.sub {
		gap: 0 10px;
	}
	.check {
		color: var(--accent);
		font-weight: 600;
	}
	.by {
		color: var(--muted);
	}
	.headline dd.mono {
		font-size: 13px;
	}
	.pair {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 20px;
		align-items: start;
	}
	@media (max-width: 900px) {
		.cols,
		.pair {
			grid-template-columns: 1fr;
		}
	}
</style>
