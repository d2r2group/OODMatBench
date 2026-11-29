<script lang="ts">
	import { afterNavigate } from '$app/navigation';
	import { asset, resolve } from '$app/paths';
	import { page } from '$app/state';
	import { isActive, NAV } from '$lib/nav';
	import ThemeToggle from './ThemeToggle.svelte';

	// The route id ("/explore", "/datasets/[name]") is the path without the base path, both in the
	// prerendered HTML and in the browser.
	const route = $derived(page.route.id ?? '');

	// Below 860px the links fold into a menu button; it closes on navigation, Escape and any click
	// outside the menu.
	let open = $state(false);
	let nav: HTMLElement | undefined = $state();
	afterNavigate(() => (open = false));
</script>

<svelte:window
	onkeydown={(e) => {
		if (e.key === 'Escape') open = false;
	}}
	onclick={(e) => {
		if (open && nav && !e.composedPath().includes(nav)) open = false;
	}}
/>

<header>
	<div class="wrap">
		<a class="brand" href={resolve('/')} aria-label="OODMatBench overview">
			<img class="light-only" src={asset('/logo/mark.svg')} alt="" height="26" />
			<img class="dark-only" src={asset('/logo/mark-dark.svg')} alt="" height="26" />
			<span>OODMatBench</span>
		</a>
		<nav aria-label="Main" bind:this={nav}>
			<button
				class="menu"
				aria-expanded={open}
				aria-controls="nav-links"
				aria-label={open ? 'Close menu' : 'Open menu'}
				onclick={() => (open = !open)}
			>
				<svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
					{#if open}
						<path d="M5 5l10 10M15 5L5 15" />
					{:else}
						<path d="M3 6h14M3 10h14M3 14h14" />
					{/if}
				</svg>
			</button>
			<div class="links" id="nav-links" class:open>
				{#each NAV as item (item.href)}
					<a
						href={resolve(item.href)}
						class:active={isActive(item.href, route)}
						aria-current={isActive(item.href, route) ? 'page' : undefined}
					>
						{item.label}
					</a>
				{/each}
			</div>
		</nav>
		<ThemeToggle />
	</div>
</header>

<style>
	header {
		position: sticky;
		top: 0;
		z-index: 5;
		border-bottom: 1px solid var(--line);
		background: var(--surface);
	}
	.wrap {
		display: flex;
		align-items: center;
		gap: 24px;
		height: 60px;
	}
	.brand {
		flex: none;
		display: flex;
		align-items: center;
		gap: 10px;
		color: var(--ink);
		font: 900 20px/1 var(--font-display);
		letter-spacing: -0.3px;
	}
	.brand:hover {
		text-decoration: none;
	}
	.brand img {
		height: 26px;
		width: auto;
	}
	nav {
		margin-left: auto;
		min-width: 0;
	}
	.links {
		display: flex;
		gap: 4px;
	}
	.menu {
		display: none;
		width: 34px;
		height: 34px;
		place-items: center;
		border: 1px solid var(--line);
		border-radius: 6px;
		background: var(--surface);
		color: var(--ink-2);
		cursor: pointer;
	}
	.menu svg {
		pointer-events: none;
	}
	.menu path {
		fill: none;
		stroke: currentColor;
		stroke-width: 1.8;
		stroke-linecap: round;
	}
	nav a {
		padding: 6px 10px;
		border-radius: 6px;
		color: var(--ink-2);
		font-size: 14px;
		font-weight: 500;
		white-space: nowrap;
	}
	nav a:hover {
		color: var(--ink);
		text-decoration: none;
	}
	nav a.active {
		color: var(--accent);
		background: var(--accent-soft);
	}
	/* The full header needs ~845px. */
	@media (max-width: 860px) {
		.wrap {
			gap: 12px;
		}
		.menu {
			display: grid;
		}
		.links {
			display: none;
			position: absolute;
			top: 100%;
			right: 0;
			left: 0;
			flex-direction: column;
			max-height: calc(100dvh - 60px); /* scrolls on a phone held sideways */
			overflow-y: auto;
			padding: 8px 16px 12px;
			border-bottom: 1px solid var(--line);
			background: var(--surface);
			box-shadow: 0 8px 16px rgb(0 0 0 / 0.12);
		}
		.links.open {
			display: flex;
		}
		nav a {
			padding: 10px 12px;
			font-size: 15px;
		}
	}
	@media (max-width: 300px) {
		.brand span {
			display: none;
		}
	}
</style>
