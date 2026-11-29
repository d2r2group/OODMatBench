import adapter from '@sveltejs/adapter-static';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';

/** @type {import('@sveltejs/kit').Config} */
const config = {
	preprocess: vitePreprocess(),
	kit: {
		// Every route is prerendered to static HTML in build/ (GitHub Pages).
		adapter: adapter({ fallback: '404.html' }),
		// GitHub Pages project URL (`/<repo>`): set BASE_PATH at build time; empty for a custom
		// domain or local preview.
		paths: { base: process.env.BASE_PATH ?? '' }
	}
};

export default config;
