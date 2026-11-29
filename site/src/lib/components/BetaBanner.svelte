<script lang="ts">
	import { resolve } from '$app/paths';
</script>

<!-- Site-wide beta notice, shown under the header on every page. -->
<div class="beta" role="note">
	<div class="wrap">
		<span class="tag">Beta</span>
		<span>
			This is a beta version of OODMatBench. Until the accompanying paper is published, results,
			splits and pages may still change, and <a href={resolve('/submit')}>submissions</a> are not yet
			accepted.
		</span>
	</div>
</div>

<style>
	.beta {
		border-bottom: 1px solid var(--line);
		background: var(--accent-soft);
		color: var(--ink-2);
		font-size: 14px;
	}
	.wrap {
		display: flex;
		align-items: baseline;
		gap: 10px;
		padding-block: 8px;
	}
	.tag {
		flex: none;
		padding: 1px 8px;
		border-radius: 999px;
		background: var(--accent);
		color: var(--surface);
		font-size: 12px;
		font-weight: 600;
		letter-spacing: 0.3px;
		text-transform: uppercase;
	}
</style>
