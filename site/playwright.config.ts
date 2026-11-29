import { defineConfig, devices } from '@playwright/test';

// Smoke test of every route on the built site (`make sitesmoke`: `make site`, then this against
// `vite preview`). Desktop Chromium and a phone-width viewport. A build with BASE_PATH (a GitHub
// Pages project URL) is served under that path; the spec prefixes its routes with it.
const PORT = 4173;

export default defineConfig({
	testDir: 'e2e',
	fullyParallel: true,
	forbidOnly: !!process.env.CI,
	reporter: process.env.CI ? 'github' : 'list',
	use: { baseURL: `http://localhost:${PORT}` },
	projects: [
		{ name: 'desktop', use: { ...devices['Desktop Chrome'] } },
		{ name: 'phone', use: { ...devices['Desktop Chrome'], viewport: { width: 390, height: 844 } } }
	],
	webServer: {
		command: `npm run preview -- --port ${PORT} --strictPort`,
		port: PORT,
		reuseExistingServer: !process.env.CI
	}
});
