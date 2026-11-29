<script lang="ts">
	import { resolve } from '$app/paths';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import { colorOf, fmtRatio } from '$lib/transforms';

	// Splits index (DESIGN.md §4): the split types in the paper's order with what MatFold holds
	// out, their group, the tasks it averages over and the geometric mean degradation over models.
	let { data } = $props();
	const meta = $derived(data.meta);
	const groupLabel = $derived(Object.fromEntries(meta.split_groups.map((g) => [g.name, g.label])));
	const nTasks = $derived(meta.order.datasets.length);
	// Tasks a split's average leaves out (a duplicate split), with the reason.
	const leftOut = (split: string, tasks: string[]) =>
		meta.order.datasets
			.filter((d) => !tasks.includes(d))
			.map((d) => {
				const dup = meta.duplicates.find((x) => x.dataset === d && x.split === split);
				return dup ? `${d} (duplicate of ${dup.duplicate_of})` : d;
			});
</script>

<PageIntro
	title="Splits"
	lead="MatFold holds out whole groups of materials from training: a composition, a chemical system, a space group, an element. Splits are ordered by how much they raise the error, as the geometric mean degradation over models."
/>

<section class="panel">
	<div class="scroll">
		<table class="data">
			<thead>
				<tr>
					<th>Split</th>
					<th>Group</th>
					<th>Held out from training</th>
					<th class="num" title="tasks the split's averages run over">Tasks</th>
					<th class="num" title="geometric mean over models of the per-split degradation">
						Degradation (geometric mean)
					</th>
				</tr>
			</thead>
			<tbody>
				{#each meta.splits as s (s.name)}
					<tr>
						<td>
							<span class="dot" style:background={colorOf(meta.colors.splits, s.name)}></span>
							<a href={resolve('/splits/[name]', { name: s.name })}>{s.name}</a>
							<span class="lbl">{s.label}</span>
						</td>
						<td>{groupLabel[s.group] ?? s.group}</td>
						<td class="wrap-cell">{s.holds_out}</td>
						<td
							class="num"
							title={s.datasets.length < nTasks
								? `without ${leftOut(s.name, s.datasets).join(', ')}`
								: 'every task'}
						>
							{s.datasets.length}{s.datasets.length < nTasks ? ` ${meta.duplicate_mark}` : ''}
						</td>
						<td class="num">{s.difficulty == null ? 'reference' : fmtRatio(s.difficulty)}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
	<p class="note">
		Degradation = a model's OOD test MAE / its random-split test MAE; the column is the geometric
		mean over models of each model's geometric mean over the split's tasks. Validation sets are
		random in every split.
	</p>
	{#each meta.splits.filter((s) => s.datasets.length < nTasks) as s (s.name)}
		<p class="note">
			{meta.duplicate_mark}
			{s.name} averages over {s.datasets.length} tasks, without {leftOut(s.name, s.datasets).join(
				', '
			)}, so its value is not over the same tasks as the other splits.
		</p>
	{/each}
	<dl class="groups">
		{#each meta.split_groups as g (g.name)}
			<dt>{g.label}</dt>
			<dd>{g.note}</dd>
		{/each}
	</dl>
</section>

<style>
	.scroll {
		overflow-x: auto;
	}
	td .dot {
		margin-right: 6px;
	}
	.lbl {
		margin-left: 6px;
		color: var(--muted);
	}
	.groups {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 4px 12px;
		margin: 12px 0 0;
		color: var(--ink-2);
		font-size: 14px;
	}
	.groups dt {
		font-weight: 600;
	}
	.groups dd {
		margin: 0;
	}
	td.wrap-cell {
		min-width: 220px;
		white-space: normal;
	}
</style>
