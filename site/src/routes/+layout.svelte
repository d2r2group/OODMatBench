<script lang="ts">
	import '@fontsource/lato/900.css';
	import '@fontsource/ibm-plex-sans/400.css';
	import '@fontsource/ibm-plex-sans/500.css';
	import '@fontsource/ibm-plex-sans/600.css';
	import '@fontsource/ibm-plex-mono/400.css';
	import '@fontsource/ibm-plex-mono/500.css';
	import '../app.css';

	import BetaBanner from '$lib/components/BetaBanner.svelte';
	import Footer from '$lib/components/Footer.svelte';
	import Header from '$lib/components/Header.svelte';

	let { data, children } = $props();
</script>

<Header />
<BetaBanner />
<main class="wrap">
	{@render children()}
</main>
<Footer version={data.meta.package_version} />
