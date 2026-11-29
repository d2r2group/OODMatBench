<script lang="ts">
	import { resolve } from '$app/paths';
	import InputBadge from '$lib/components/InputBadge.svelte';
	import StatusBadges from '$lib/components/StatusBadges.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import { fmtParams } from '$lib/detail';
	import { CI_SCOPE, colorOf, fmtCi, fmtRatioCi, rankLabel } from '$lib/transforms';

	// Models index (DESIGN.md §4): one card per model, by headline rank, with its input, size and
	// headline numbers.
	let { data } = $props();
	const { meta, ranked } = $derived(data);
</script>

<PageIntro
	title="Models"
	lead="The benchmarked models, by headline OOD nMAE. Each was trained once per task and split with its own settings; composition-only models (C) see the formula, structure models (S) the crystal structure."
/>

<ul class="cards">
	{#each ranked as m (m.name)}
		<li class="card">
			<div class="top">
				<span class="dot" style:background={colorOf(meta.colors.models, m.name)}></span>
				<a class="name" href={resolve('/models/[name]', { name: m.name })}>{m.name}</a>
				<InputBadge input={m.input} />
				<StatusBadges verified={m.verified} external={m.external_data} />
				<span
					class="rank mono"
					title="headline rank (95 % rank interval){m.external_data
						? ', among the models with external training data'
						: ''}"
				>
					rank {rankLabel(m.rank, m.rank_ci)}
				</span>
			</div>
			<p class="desc">{m.description}</p>
			<dl>
				<dt>OOD nMAE</dt>
				<dd>{fmtCi(m.ood_nmae, m.ci.ood_nmae)}</dd>
				<dt>OOD nMAE (median)</dt>
				<dd title="rank {m.rank_median} by the median">
					{fmtCi(m.ood_nmae_median, m.ci.ood_nmae_median)}
				</dd>
				<dt>random nMAE</dt>
				<dd>{fmtCi(m.random_nmae, m.ci.random_nmae)}</dd>
				<dt>degradation</dt>
				<dd>{fmtRatioCi(m.degradation, m.ci.degradation)}</dd>
				<dt>OOD R² (median)</dt>
				<dd>{fmtCi(m.ood_r2, m.ci.ood_r2, 2)}</dd>
				<dt>parameters</dt>
				<dd>{fmtParams(m.n_params)}</dd>
			</dl>
		</li>
	{/each}
</ul>
<p class="note">
	{CI_SCOPE} (<a href="{resolve('/about')}#cis">details</a>) Rank interval: the ranks a model takes
	in 95 % of the resamples. Whether two models differ is shown by their paired difference (<a
		href={resolve('/compare')}
	>
		Compare
	</a>), not by overlapping CIs. OOD nMAE (median): the median over the same cells instead of the
	mean, a robustness view that a single blown-up cell cannot move; the ranking uses the mean.
</p>

<style>
	.cards {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
		gap: 12px;
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.card {
		padding: 14px 16px;
		border: 1px solid var(--line);
		border-radius: 10px;
		background: var(--surface);
	}
	.top {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.name {
		font-weight: 600;
	}
	.rank {
		margin-left: auto;
		color: var(--ink-2);
		font-size: 13px;
	}
	.desc {
		margin: 8px 0 10px;
		color: var(--ink-2);
		font-size: 14px;
	}
	dl {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 2px 12px;
		margin: 0;
		font-size: 13px;
	}
	dt {
		color: var(--muted);
	}
	dd {
		margin: 0;
		font-family: var(--font-mono);
		font-variant-numeric: tabular-nums;
		text-align: right;
	}
</style>
