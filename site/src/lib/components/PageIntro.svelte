<script lang="ts">
	import type { Snippet } from 'svelte';

	// Title and one-line lead of a page, optionally a line of links below it and, on a detail page,
	// a link back to its overview (`back`: resolved href and label).
	let {
		title,
		lead,
		back,
		children
	}: {
		title: string;
		lead: string;
		back?: { href: string; label: string };
		children?: Snippet;
	} = $props();
</script>

<svelte:head>
	<title>{title} · OODMatBench</title>
	<meta name="description" content={lead} />
</svelte:head>

<section class="intro" class:detail={back}>
	{#if back}<a class="back" href={back.href}><span aria-hidden="true">←</span> {back.label}</a>{/if}
	<h1>{title}</h1>
	<p class="sub">{lead}</p>
	{#if children}<p class="more">{@render children()}</p>{/if}
</section>

<style>
	.intro {
		padding: 40px 0 24px;
	}
	.intro.detail {
		padding-top: 24px;
	}
	.back {
		display: inline-flex;
		gap: 6px;
		align-items: center;
		margin-bottom: 14px;
		padding: 4px 10px;
		border: 1px solid var(--line);
		border-radius: 6px;
		color: var(--ink-2);
		font-size: 13px;
		font-weight: 500;
	}
	.back:hover {
		color: var(--accent);
		border-color: var(--accent);
		text-decoration: none;
	}
	.more {
		margin: 8px 0 0;
		color: var(--muted);
		font-size: 14px;
	}
	h1 {
		margin: 0 0 12px;
		overflow-wrap: anywhere;
	}
	@media (max-width: 560px) {
		h1 {
			font-size: 30px;
		}
	}
</style>
