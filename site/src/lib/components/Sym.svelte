<script lang="ts">
	// Plain text with each `τ_b` set as τ with a subscript b (Kendall's tau-b).
	let { text }: { text: string } = $props();
	const parts = $derived(text.split('τ_b'));
</script>

{#each parts as part, i (i)}{#if i > 0}τ<sub>b</sub>{/if}{part}{/each}
