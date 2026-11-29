<script lang="ts">
	import { resolve } from '$app/paths';
	import Heatmap from '$lib/components/charts/Heatmap.svelte';
	import InputBadge from '$lib/components/InputBadge.svelte';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import {
		CI_SCOPE,
		colorOf,
		fmtCi,
		fmtRatioCi,
		matbenchTaskUrl,
		unitLabel
	} from '$lib/transforms';

	// One task (DESIGN.md §3, §4): Matbench-style per-task leaderboard, the model × split heatmap
	// of this task (Fig. 2 row) and the split sizes.
	let { data } = $props();
	const { meta, dataset: d, models, results, ranking, sizes } = $derived(data);
	const dup = $derived(meta.duplicates.find((x) => x.dataset === d.name));
</script>

<PageIntro
	title={d.matbench_name}
	back={{ href: resolve('/datasets'), label: 'All tasks' }}
	lead="{d.target} [{unitLabel(d.unit)}] · {d.n.toLocaleString(
		'en-US'
	)} materials · MAD {d.mad.toPrecision(4)} {unitLabel(d.unit)}"
>
	Original task: <a
		href={matbenchTaskUrl(d.matbench_name)}
		target="_blank"
		rel="noopener noreferrer"
	>
		matbench_v0.1 {d.matbench_name} on Matbench
	</a>
</PageIntro>

<div class="stack">
	<section class="panel" aria-labelledby="ranking-title">
		<h2 id="ranking-title">Leaderboard</h2>
		<p class="psub">
			Models by OOD nMAE on this task (mean over its OOD splits{dup
				? `, ${dup.split} excluded`
				: ''}), with 95 % bootstrap CIs
		</p>
		<div class="scroll">
			<table class="data">
				<thead>
					<tr>
						<th>#</th>
						<th>Model</th>
						<th class="num">OOD nMAE</th>
						<th class="num">random nMAE</th>
						<th class="num">degradation</th>
						<th class="num">OOD R² (median)</th>
					</tr>
				</thead>
				<tbody>
					{#each ranking as r (r.model)}
						<tr>
							<td class="mono">{r.place ?? '–'}</td>
							<td>
								<span class="dot" style:background={colorOf(meta.colors.models, r.model)}></span>
								<a href={resolve('/models/[name]', { name: r.model })}>{r.model}</a><InputBadge
									input={r.input}
								/>
							</td>
							<td class="num">{fmtCi(r.ood_nmae, r.ci.ood_nmae)}</td>
							<td class="num">{fmtCi(r.random_nmae, r.ci.random_nmae)}</td>
							<td class="num">{fmtRatioCi(r.degradation, r.ci.degradation)}</td>
							<td class="num">{fmtCi(r.ood_r2, r.ci.ood_r2, 2)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="note">
			Places by point estimate. Overlapping CIs do not mean the order is unresolved: all models
			share the test resamples, so their paired difference can be resolved while their CIs overlap (<a
				href={resolve('/compare')}
			>
				Compare
			</a>
			shows it for the headline). {CI_SCOPE} Degradation = OOD MAE / random MAE, geometric mean over the
			OOD splits.
		</p>
	</section>

	<Heatmap data={{ models, by_split: [], results }} {meta} datasets={[d]} fixed={d.name} />

	<section class="panel" aria-labelledby="sizes-title">
		<h2 id="sizes-title">Splits</h2>
		<p class="psub">Train / val / test sizes of each 70/10/20 holdout and its held-out groups</p>
		<div class="scroll">
			<table class="data">
				<thead>
					<tr>
						<th>Split</th>
						<th class="num">train</th>
						<th class="num">val</th>
						<th class="num">test</th>
						<th class="num">held-out groups</th>
					</tr>
				</thead>
				<tbody>
					{#each sizes as s (s.split)}
						<tr class:dup={s.duplicate_of}>
							<td>
								<span class="dot" style:background={colorOf(meta.colors.splits, s.split)}></span>
								<a href={resolve('/splits/[name]', { name: s.split })}>{s.split}</a>{s.duplicate_of
									? ` ${meta.duplicate_mark}`
									: ''}
							</td>
							<td class="num">{s.n_train ?? '–'}</td>
							<td class="num">{s.n_val ?? '–'}</td>
							<td class="num">{s.n_test ?? '–'}</td>
							<td class="num">{s.n_held_out_groups ?? '–'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		{#if dup}<p class="note">{dup.note}; excluded from every aggregate.</p>{/if}
		<p class="note">
			Validation sets are random (in distribution) in every split; only the test set is OOD.
		</p>
	</section>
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
	td .dot {
		margin-right: 6px;
	}
	tr.dup td {
		color: var(--muted);
	}
	.mono {
		font-size: 13px;
	}
</style>
