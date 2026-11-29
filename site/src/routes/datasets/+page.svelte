<script lang="ts">
	import { resolve } from '$app/paths';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import { colorOf, fmt, unitLabel } from '$lib/transforms';

	// Tasks index (DESIGN.md §3): the Matbench "Benchmark Info" columns, by number of samples.
	let { data } = $props();
	const { meta, datasets, best } = $derived(data);
	// Materials left out of the canonical tasks (data/splits/excluded_ids.csv).
	const ex = $derived(Object.entries(meta.excluded));
	const nAll = $derived(ex.reduce((n, [, e]) => n + e.all, 0));
	const nSplit = $derived(ex.reduce((n, [, e]) => n + e.split, 0));
</script>

<PageIntro
	title="Tasks"
	lead="The Matbench regression tasks: each is split by MatFold into one random and seven OOD holdouts (70/10/20). Every task is a structure task, so composition-only models see only the formula."
/>

<section class="panel">
	<div class="scroll">
		<table class="data">
			<thead>
				<tr>
					<th>Task</th>
					<th>Target [unit]</th>
					<th class="num">Samples</th>
					<th class="num" title="mean absolute deviation of the target: the nMAE normalizer">
						MAD
					</th>
					<th>Best OOD (nMAE)</th>
				</tr>
			</thead>
			<tbody>
				{#each datasets as d (d.name)}
					{@const b = best[d.name]}
					<tr>
						<td><a href={resolve('/datasets/[name]', { name: d.name })}>{d.matbench_name}</a></td>
						<td>{d.target} [{unitLabel(d.unit)}]</td>
						<td class="num">{d.n.toLocaleString('en-US')}</td>
						<td class="num">{d.mad.toPrecision(4)}</td>
						<td>
							{#if b}
								<span class="dot" style:background={colorOf(meta.colors.models, b.model)}></span>
								{b.model} <span class="mono">{fmt(b.ood_nmae)}</span>
							{:else}–{/if}
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
	<p class="note">
		Matbench v0.1 tasks (<a
			href="https://matbench.materialsproject.org/"
			target="_blank"
			rel="noopener noreferrer"
		>
			matbench.materialsproject.org
		</a>). MAD = mean absolute deviation of the target over the task's materials; nMAE = test MAE /
		MAD, the scaling of Matbench's "scaled errors". Best OOD by point estimate; see each task for
		the CIs.
	</p>
	{#if nAll + nSplit}
		<p class="note">
			Samples exclude {nAll} materials that have no atom pair within 5 Å, whose crystal graphs are empty
			at MEGNet's cutoff ({ex
				.filter(([, e]) => e.all)
				.map(([d, e]) => `${d} ${e.all}`)
				.join(', ')}); they are in no split.{#if nSplit}
				{nSplit} more are missing from single splits ({ex
					.filter(([, e]) => e.split)
					.map(([d, e]) => `${e.split} from ${d} ${e.splits.join(', ')}`)
					.join('; ')}).{/if}
		</p>
	{/if}
</section>

<style>
	.scroll {
		overflow-x: auto;
	}
	td .dot {
		margin-right: 4px;
	}
</style>
