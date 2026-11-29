<script lang="ts">
	import type { Input } from '$lib/types';

	// `C` composition / `S` structure input, the full name in the tooltip (DESIGN.md §6, §8).
	let { input }: { input: Input } = $props();
</script>

<span class="badge {input}" title="{input} input">{input === 'structure' ? 'S' : 'C'}</span>

<style>
	.badge {
		display: inline-block;
		margin-left: 6px;
		padding: 2px 5px;
		border: 1px solid currentColor;
		border-radius: 4px;
		font: 600 10px/1 var(--font-mono);
		vertical-align: 1px;
	}
	.composition {
		color: var(--input-composition);
	}
	.structure {
		color: var(--input-structure);
	}
</style>
