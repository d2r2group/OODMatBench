<script lang="ts">
	// Light by default (system preference), switched by this toggle: `data-theme` on <html>,
	// remembered in localStorage when it is available (app.html applies it before first paint).
	let dark = $state(false);

	$effect(() => {
		const root = document.documentElement;
		dark = root.dataset.theme
			? root.dataset.theme === 'dark'
			: matchMedia('(prefers-color-scheme: dark)').matches;
	});

	function toggle() {
		dark = !dark;
		const theme = dark ? 'dark' : 'light';
		document.documentElement.dataset.theme = theme;
		try {
			localStorage.setItem('oodmb-theme', theme);
		} catch {
			// storage blocked: the choice lasts for this page view only
		}
	}
</script>

<button
	class="theme"
	type="button"
	onclick={toggle}
	aria-label={dark ? 'Switch to light theme' : 'Switch to dark theme'}
	title={dark ? 'Light theme' : 'Dark theme'}
>
	{dark ? '☀' : '☾'}
</button>

<style>
	.theme {
		flex: none;
		width: 34px;
		height: 34px;
		border: 1px solid var(--line);
		border-radius: 6px;
		background: var(--surface);
		color: var(--ink-2);
		font-size: 16px;
		cursor: pointer;
	}
</style>
