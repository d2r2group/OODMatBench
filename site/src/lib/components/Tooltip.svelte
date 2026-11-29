<script lang="ts">
	import type { Snippet } from 'svelte';

	// Tooltip inside a `.chart` container at (x, y) px; it opens to the left of points in the
	// right half so it stays inside the chart.
	let { x, y, width, children }: { x: number; y: number; width: number; children: Snippet } =
		$props();
	const left = $derived(x > width / 2);
</script>

<div
	class="tip"
	role="status"
	style:left={left ? 'auto' : `${x + 14}px`}
	style:right={left ? `${width - x + 14}px` : 'auto'}
	style:top={`${y}px`}
>
	{@render children()}
</div>

<style>
	.tip {
		position: absolute;
		z-index: 3;
		min-width: 200px;
		max-width: min(360px, 90vw);
		padding: 8px 10px;
		border: 1px solid var(--line);
		border-radius: 8px;
		background: var(--surface);
		box-shadow: 0 4px 16px rgb(0 0 0 / 0.12);
		color: var(--ink);
		font: 12px/1.45 var(--font-mono);
		font-variant-numeric: tabular-nums;
		pointer-events: none;
	}
	.tip :global(.h) {
		margin-bottom: 4px;
		font-family: var(--font-text);
		font-weight: 600;
	}
	.tip :global(.r) {
		display: flex;
		align-items: center;
		gap: 8px;
	}
	.tip :global(.r .n) {
		flex: 1;
		font-family: var(--font-text);
	}
	.tip :global(.m) {
		color: var(--muted);
		font-family: var(--font-text);
	}
</style>
