<script lang="ts">
	import type { Snippet } from 'svelte';
	import Segmented from './Segmented.svelte';
	import Sym from './Sym.svelte';

	// A chart with its title, one row of controls, a chart/table toggle, a one-line takeaway and
	// notes (DESIGN.md §1, §7): every chart has a table view, so identity is never colour alone.
	let {
		title,
		sub,
		id,
		controls,
		chart,
		table,
		takeaway,
		notes = []
	}: {
		title: string;
		sub: string;
		id?: string;
		controls?: Snippet;
		chart: Snippet;
		table: Snippet;
		takeaway?: string;
		notes?: string[];
	} = $props();

	let view = $state<'chart' | 'table'>('chart');
</script>

<section class="panel" {id} aria-labelledby={id ? `${id}-title` : undefined}>
	<h2 id={id ? `${id}-title` : undefined}>{title}</h2>
	<p class="psub"><Sym text={sub} /></p>
	<div class="controls">
		{@render controls?.()}
		<span class="view">
			<Segmented
				label="Chart or table"
				bind:value={view}
				options={[
					{ value: 'chart', label: 'Chart' },
					{ value: 'table', label: 'Table' }
				]}
			/>
		</span>
	</div>
	{#if view === 'chart'}
		{@render chart()}
	{:else}
		<div class="scroll">{@render table()}</div>
	{/if}
	{#if takeaway}
		<p class="takeaway"><Sym text={takeaway} /></p>
	{/if}
	{#each notes as n (n)}
		<p class="note"><Sym text={n} /></p>
	{/each}
</section>

<style>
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
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px 12px;
		margin-bottom: 8px;
	}
	.view {
		margin-left: auto;
	}
	.scroll {
		overflow-x: auto;
	}
	.takeaway {
		margin: 12px 0 0;
		padding-left: 10px;
		border-left: 3px solid var(--gold);
		color: var(--ink-2);
		font-size: 14px;
	}
</style>
