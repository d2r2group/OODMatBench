<script lang="ts" generics="T extends string">
	// Segmented toggle (DESIGN.md §8): one pressed option; `disabled` options cannot be chosen.
	let {
		options,
		value = $bindable(),
		label,
		disabled = []
	}: {
		options: readonly { value: T; label: string; title?: string }[];
		value: T;
		label: string;
		disabled?: readonly T[];
	} = $props();
</script>

<div class="seg" role="group" aria-label={label}>
	{#each options as o (o.value)}
		<button
			type="button"
			aria-pressed={value === o.value}
			title={o.title}
			disabled={disabled.includes(o.value)}
			onclick={() => (value = o.value)}
		>
			{o.label}
		</button>
	{/each}
</div>

<style>
	.seg {
		display: inline-flex;
		flex-wrap: wrap;
		overflow: hidden;
		border: 1px solid var(--line);
		border-radius: 8px;
	}
	button {
		padding: 7px 12px;
		border: 0;
		background: transparent;
		color: var(--ink-2);
		font: 500 13px/1 var(--font-text);
		cursor: pointer;
	}
	button + button {
		border-left: 1px solid var(--line);
	}
	button[aria-pressed='true'] {
		background: var(--accent-soft);
		color: var(--accent);
	}
	button:disabled {
		color: var(--muted);
		opacity: 0.5;
		cursor: not-allowed;
	}
</style>
