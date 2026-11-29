<script lang="ts">
	import { resolve } from '$app/paths';
	import { CI_SCOPE, colorOf, fmt, fmtCi, fmtRatio, fmtRatioCi, rankLabel } from '$lib/transforms';
	import type { Meta, ModelSummary } from '$lib/types';
	import InputBadge from './InputBadge.svelte';
	import StatusBadges from './StatusBadges.svelte';

	// Overview side panel (DESIGN.md §5): models by headline OOD nMAE with rank intervals, the
	// nMAE as a CI bar and the degradation; `hover` is shared with the degradation profile. The
	// models trained with external data get a second panel (`external`).
	let {
		ranked,
		meta,
		external = false,
		hover = $bindable(null)
	}: { ranked: ModelSummary[]; meta: Meta; external?: boolean; hover?: string | null } = $props();
	const titleId = $derived(external ? 'ranking-external-title' : 'ranking-title');

	const lo = $derived(Math.min(...ranked.map((m) => m.ci.ood_nmae[0] ?? m.ood_nmae)) * 0.9);
	const hi = $derived(Math.max(...ranked.map((m) => m.ci.ood_nmae[1] ?? m.ood_nmae)) * 1.04);
	const pct = (v: number) => `${(((v - lo) / (hi - lo)) * 100).toFixed(1)}%`;
</script>

<section class="panel" aria-labelledby={titleId}>
	<h2 id={titleId}>{external ? 'Ranking: external training data' : 'Ranking'}</h2>
	<p class="psub">
		{external
			? 'Models trained or pretrained on data beyond each split’s train/val sets, ranked among themselves'
			: 'Headline: OOD nMAE (test MAE / task MAD), mean over tasks × OOD splits'}
	</p>
	<div class="fit">
		<table>
			<thead>
				<tr>
					<th>Rank</th>
					<th>Model</th>
					<th>OOD nMAE, 95&nbsp;% CI</th>
					<th class="num hide-sm">nMAE</th>
					<th class="num">Degradation</th>
				</tr>
			</thead>
			<tbody>
				{#each ranked as m (m.name)}
					{@const [a, b] = m.ci.ood_nmae}
					<tr
						class:on={hover === m.name}
						onpointerenter={() => (hover = m.name)}
						onpointerleave={() => (hover = null)}
					>
						<td class="rank mono" title="95 % rank interval {m.rank_ci[0]}–{m.rank_ci[1]}">
							{rankLabel(m.rank, m.rank_ci)}
						</td>
						<td class="model">
							<span class="dot" style:background={colorOf(meta.colors.models, m.name)}></span>
							{m.name}<span class="badges">
								<InputBadge input={m.input} /><StatusBadges
									verified={m.verified}
									external={m.external_data}
								/>
							</span>
						</td>
						<td class="ci" title={fmtCi(m.ood_nmae, m.ci.ood_nmae)}>
							<div class="cibar">
								{#if a != null && b != null}
									<div
										class="band"
										style:left={pct(a)}
										style:width="calc({pct(b)} - {pct(a)})"
									></div>
								{/if}
								<div class="pt" style:left={pct(m.ood_nmae)}></div>
							</div>
						</td>
						<td class="num mono hide-sm">{fmt(m.ood_nmae)}</td>
						<td class="num mono" title={fmtRatioCi(m.degradation, m.ci.degradation)}>
							{fmtRatio(m.degradation)}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
	<p class="note">
		Rank interval (e.g. 5–7): the ranks a model takes in 95 % of the bootstrap resamples. Whether
		two models differ is shown by their paired difference (<a href={resolve('/compare')}>
			Compare
		</a>), not by overlapping CIs: all models share the resamples, so a difference can be resolved
		while their CIs overlap. {CI_SCOPE} (<a href="{resolve('/about')}#cis">details</a>) Degradation
		= OOD MAE / random MAE, geometric mean.
	</p>
</section>

<style>
	.fit {
		container-type: inline-size;
		overflow-x: auto;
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
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 14px;
	}
	th {
		padding: 4px 6px;
		border-bottom: 1px solid var(--line);
		color: var(--muted);
		font-size: 12px;
		font-weight: 500;
		text-align: left;
	}
	td {
		padding: 7px 6px;
		border-bottom: 1px solid var(--line);
		vertical-align: middle;
	}
	tr.on,
	tbody tr:hover {
		background: var(--accent-soft);
	}
	.rank {
		width: 44px;
		color: var(--ink-2);
	}
	.model {
		white-space: nowrap;
	}
	.badges {
		display: inline-flex; /* drops the whitespace between the badges */
	}
	.model .dot {
		margin-right: 6px;
		vertical-align: -1px;
	}
	.ci {
		width: 40%;
		min-width: 24px;
	}
	.cibar {
		position: relative;
		height: 14px;
	}
	.band {
		position: absolute;
		top: 5px;
		height: 4px;
		border-radius: 2px;
		background: color-mix(in srgb, var(--accent) 30%, transparent);
	}
	.pt {
		position: absolute;
		top: 2px;
		width: 10px;
		height: 10px;
		margin-left: -5px;
		border-radius: 50%;
		background: var(--accent);
		box-shadow: 0 0 0 2px var(--surface);
	}
	.num {
		font-size: 13px;
		text-align: right;
		white-space: nowrap;
	}
	/* The table must fit the panel, not the viewport: the side column is narrowest just above the
	   900px grid breakpoint. The CI dot already shows the nMAE value. */
	@container (max-width: 400px) {
		th,
		td {
			padding-inline: 4px;
		}
		.hide-sm {
			display: none;
		}
	}
	/* Phones: the badges go below the name; anything narrower still scrolls inside the panel. */
	@container (max-width: 300px) {
		.badges {
			display: flex;
			margin: 2px 0 0 9px;
		}
	}
</style>
