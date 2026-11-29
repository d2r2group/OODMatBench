<script lang="ts">
	import { resolve } from '$app/paths';

	let { version }: { version: string } = $props();
</script>

<footer>
	<div class="wrap">
		<span>OODMatBench · package {version}</span>
		<a href={resolve('/about')}>Cite · paper · data</a>
	</div>
</footer>

<style>
	footer {
		margin-top: 48px;
		border-top: 1px solid var(--line);
		color: var(--muted);
		font-size: 14px;
	}
	.wrap {
		display: flex;
		flex-wrap: wrap;
		justify-content: space-between;
		gap: 8px;
		padding-block: 20px;
	}
</style>
