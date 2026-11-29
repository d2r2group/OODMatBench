<script lang="ts">
	import { markerPath } from '$lib/charts';

	// A dataset marker as a small inline SVG, for legends and tables.
	let {
		marker,
		color = 'var(--ink-2)',
		size = 12
	}: { marker: string; color?: string; size?: number } = $props();
</script>

<svg width={size} height={size} viewBox="-6 -6 12 12" aria-hidden="true">
	<path d={markerPath(marker, 4.2)} fill={color} stroke="var(--ring)" stroke-width="0.8" />
</svg>
