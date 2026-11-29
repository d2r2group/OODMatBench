<script lang="ts">
	import AgreementChart from '$lib/components/charts/AgreementChart.svelte';
	import DistanceChart from '$lib/components/charts/DistanceChart.svelte';
	import Heatmap from '$lib/components/charts/Heatmap.svelte';
	import InputChart from '$lib/components/charts/InputChart.svelte';
	import RankChart from '$lib/components/charts/RankChart.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';

	// Explore (DESIGN.md §4): interactive versions of the paper's main-text analyses, Figs 2–6.
	let { data } = $props();
	const lb = $derived({ models: data.models, by_split: data.by_split });
	const SECTIONS = [
		['heatmap', 'Error per task'],
		['input', 'Composition vs structure'],
		['ranks', 'Rank changes'],
		['agreement', 'Validation vs test'],
		['distance', 'Split distance']
	] as const;
</script>

<PageIntro
	title="Explore"
	lead="Model × split errors per task, composition vs structure models, rank changes from the random split to each OOD split, validation vs test ranking agreement and degradation vs split distance."
/>

<nav class="toc" aria-label="On this page">
	{#each SECTIONS as [id, label] (id)}
		<a href="#{id}">{label}</a>
	{/each}
</nav>

<div class="stack">
	<Heatmap
		data={{ models: data.models, by_split: data.by_split, results: data.results }}
		meta={data.meta}
		datasets={data.datasets}
	/>
	<InputChart rows={data.inputGroups} {lb} meta={data.meta} />
	<RankChart ranks={data.ranks} meta={data.meta} />
	<div class="pair">
		<AgreementChart valTest={data.agreement} meta={data.meta} />
		<DistanceChart diagnostics={data.diagnostics} meta={data.meta} />
	</div>
</div>

<style>
	.toc {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		margin: 0 0 20px;
	}
	.toc a {
		padding: 4px 12px;
		border: 1px solid var(--line);
		border-radius: 999px;
		background: var(--surface-2);
		color: var(--ink-2);
		font-size: 14px;
	}
	.stack {
		display: grid;
		gap: 20px;
	}
	.stack :global(.panel) {
		scroll-margin-top: 76px;
	}
	.pair {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 20px;
		align-items: start;
	}
	@media (max-width: 900px) {
		.pair {
			grid-template-columns: 1fr;
		}
	}
</style>
