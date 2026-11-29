<script lang="ts">
	import { colorOf } from '$lib/transforms';
	import type { Meta } from '$lib/types';
	import Marker from './Marker.svelte';

	// Legend of the per-cell charts (Figs 5, 6): split colours, then dataset markers.
	let { meta, splits, datasets }: { meta: Meta; splits: string[]; datasets: string[] } = $props();
</script>

<ul class="legend">
	{#each splits as s (s)}
		<li><span class="dot" style:background={colorOf(meta.colors.splits, s)}></span>{s}</li>
	{/each}
</ul>
<ul class="legend">
	{#each datasets as d (d)}
		<li><Marker marker={meta.markers[d] ?? 'o'} />{d}</li>
	{/each}
</ul>
