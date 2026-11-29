<script lang="ts">
	import { resolve } from '$app/paths';
	import DegradationProfile from '$lib/components/charts/DegradationProfile.svelte';
	import RankingPanel from '$lib/components/RankingPanel.svelte';
	import { colorOf, fmt, fmtRatio, unitLabel } from '$lib/transforms';

	// Overview (DESIGN.md §5): the degradation profile with the ranking beside it, then the split
	// types and the Matbench tasks.
	let { data } = $props();
	const { meta, facts: f, ranked, external, lb, takeaway, datasets, best } = $derived(data);
	let hover = $state<string | null>(null);
	const groupLabel = $derived(Object.fromEntries(meta.split_groups.map((g) => [g.name, g.label])));
</script>

<svelte:head>
	<title>OODMatBench</title>
	<meta
		name="description"
		content="How far can materials property models reach out of distribution? Matbench tasks, MatFold OOD splits."
	/>
</svelte:head>

<section class="hero">
	<h1>How far can materials models reach <em>out of distribution</em>?</h1>
	<p class="sub">
		Each model is trained on the Matbench tasks with MatFold splits that hold out whole chemical or
		structural groups, and compared with its own error on a random split.
	</p>
	<ul class="facts">
		<li><b>{f.models}</b> models</li>
		<li><b>{f.datasets}</b> Matbench tasks</li>
		<li><b>{f.oodSplits}</b> OOD split types (MatFold)</li>
		<li><b>70/10/20</b> train/val/test, one holdout per split</li>
		<li><b>95 %</b> bootstrap CIs (<a href="{resolve('/about')}#cis">test sampling only</a>)</li>
	</ul>
</section>

<div class="grid">
	<DegradationProfile {lb} {meta} {takeaway} bind:hover />
	<div class="rank-panel">
		<RankingPanel {ranked} {meta} bind:hover />
		{#if external.length}
			<div class="external"><RankingPanel ranked={external} {meta} external bind:hover /></div>
		{/if}
	</div>
</div>

<section class="block">
	<h2>Split types</h2>
	<p class="bsub">What MatFold holds out from training, and the mean degradation over models</p>
	<ul class="chips">
		{#each meta.splits as s (s.name)}
			<li class="chip">
				<div class="grp">{groupLabel[s.group] ?? s.group}</div>
				<div class="top">
					<a class="mono" href={resolve('/splits/[name]', { name: s.name })}>{s.name}</a>
					<span class="val">{s.difficulty == null ? '×1' : fmtRatio(s.difficulty)}</span>
				</div>
				<div class="bar" style:background={colorOf(meta.colors.splits, s.name)}></div>
				<p>{s.holds_out}</p>
			</li>
		{/each}
	</ul>
</section>

<section class="block">
	<h2>Tasks</h2>
	<p class="bsub">The Matbench regression tasks, by number of samples</p>
	<ul class="cards">
		{#each datasets as d (d.name)}
			{@const b = best[d.name]}
			<li class="card">
				<a class="name" href={resolve('/datasets/[name]', { name: d.name })}>{d.matbench_name}</a>
				<div class="target">{d.target} [{unitLabel(d.unit)}]</div>
				<dl>
					<dt>Samples</dt>
					<dd>{d.n.toLocaleString('en-US')}</dd>
					<dt>MAD</dt>
					<dd>{d.mad.toPrecision(4)}</dd>
				</dl>
				{#if b}
					<div class="best">
						<span class="dot" style:background={colorOf(meta.colors.models, b.model)}></span>
						Best OOD: <b>{b.model}</b><span class="mono">nMAE {fmt(b.ood_nmae)}</span>
					</div>
				{/if}
			</li>
		{/each}
	</ul>
</section>

<style>
	.hero {
		padding: 40px 0 24px;
	}
	.hero h1 {
		margin: 0 0 12px;
		max-width: 760px;
	}
	.hero em {
		font-style: normal;
		background: linear-gradient(
			transparent 68%,
			color-mix(in srgb, var(--gold) 55%, transparent) 68%
		);
	}
	.facts {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		margin: 16px 0 0;
		padding: 0;
		list-style: none;
	}
	.facts li {
		padding: 2px 12px;
		border: 1px solid var(--line);
		border-radius: 999px;
		background: var(--surface-2);
		color: var(--ink-2);
		font-size: 14px;
	}
	.facts b {
		color: var(--ink);
		font-weight: 600;
	}
	.grid {
		display: grid;
		grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
		gap: 20px;
		align-items: start;
	}
	.rank-panel {
		min-width: 0;
	}
	.external {
		margin-top: 20px;
	}
	.block {
		margin: 28px 0;
	}
	.block h2 {
		margin: 0 0 4px;
		font-size: 20px;
		font-weight: 600;
	}
	.bsub {
		margin: 0 0 14px;
		color: var(--muted);
		font-size: 14px;
	}
	.chips,
	.cards {
		display: grid;
		gap: 12px;
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.chips {
		grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
	}
	.cards {
		grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
	}
	.chip,
	.card {
		padding: 12px 14px;
		border: 1px solid var(--line);
		border-radius: 10px;
		background: var(--surface);
	}
	.chip .grp {
		color: var(--muted);
		font-size: 11px;
		letter-spacing: 0.06em;
		text-transform: uppercase;
	}
	.chip .top {
		display: flex;
		align-items: center;
		gap: 8px;
		font-weight: 500;
	}
	.chip .val {
		margin-left: auto;
		color: var(--ink-2);
		font: 500 14px var(--font-mono);
	}
	.chip .bar {
		height: 4px;
		margin: 8px 0;
		border-radius: 2px;
	}
	.chip p {
		margin: 0;
		color: var(--ink-2);
		font-size: 13px;
	}
	.card {
		padding: 14px 16px;
	}
	.card .name {
		display: block;
		font: 500 14px var(--font-mono);
	}
	.card .target {
		margin: 2px 0 10px;
		color: var(--ink-2);
		font-size: 14px;
	}
	.card dl {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 2px 12px;
		margin: 0;
		font-size: 13px;
	}
	.card dt {
		color: var(--muted);
	}
	.card dd {
		margin: 0;
		font-family: var(--font-mono);
		text-align: right;
	}
	.card .best {
		display: flex;
		align-items: center;
		gap: 6px;
		margin-top: 10px;
		padding-top: 8px;
		border-top: 1px solid var(--line);
		color: var(--ink-2);
		font-size: 13px;
	}
	.card .best b {
		color: var(--ink);
		font-weight: 600;
	}
	.card .best .mono {
		margin-left: auto;
	}
	@media (max-width: 900px) {
		.grid {
			grid-template-columns: 1fr;
		}
		.rank-panel {
			order: -1;
		}
		.hero h1 {
			font-size: 30px;
		}
	}
	@media (max-width: 560px) {
		.hero h1 {
			font-size: 26px;
		}
	}
</style>
