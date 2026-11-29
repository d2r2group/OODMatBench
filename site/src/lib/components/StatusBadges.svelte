<script lang="ts">
	// A model's status next to its name: `✓` when a maintainer reproduced its predictions
	// (`metadata.yml` `verified`), `ext` when it uses external training data (ranked separately).
	let { verified, external }: { verified: boolean; external: boolean } = $props();
</script>

{#if verified}<span class="badge ok" title="verified: a maintainer reproduced its predictions">
		✓
	</span>{/if}{#if external}<span
		class="badge ext"
		title="external training data: ranked separately from the other models"
	>
		ext
	</span>{/if}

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
	.ok {
		color: var(--accent);
	}
	.ext {
		color: var(--muted);
	}
</style>
