// Smoke test of every route of the built site: it loads without errors, has its title and the
// navigation, does not scroll sideways, opens external links in a new tab, and shows the numbers of
// results/leaderboard.json.

import { readFileSync } from 'node:fs';

import { expect, test, type Page } from '@playwright/test';

import { fmt, fmtCi } from '../src/lib/transforms';
import type { Leaderboard, Meta } from '../src/lib/types';

const read = <T>(name: string): T =>
	JSON.parse(readFileSync(new URL(`../src/lib/data/${name}`, import.meta.url), 'utf8')) as T;
const lb = read<Leaderboard>('leaderboard.json');
const meta = read<Meta>('meta.json');
const top = [...lb.models].sort((a, b) => a.rank - b.rank)[0]!;
// a build for a GitHub Pages project URL serves every route under BASE_PATH (`/<repo>`)
const at = (path: string) => `${process.env.BASE_PATH ?? ''}${path}`;

const ROUTES = [
	'/',
	'/explore',
	'/datasets',
	...lb.datasets.map((d) => `/datasets/${d.name}`),
	'/splits',
	...lb.splits.map((s) => `/splits/${s.name}`),
	'/models',
	...lb.models.map((m) => `/models/${m.name}`),
	'/compare',
	'/submit',
	'/about'
];

/** Open `path`, failing on console errors, uncaught exceptions and failed requests. */
async function open(page: Page, path: string): Promise<string[]> {
	const problems: string[] = [];
	page.on('console', (m) => {
		if (m.type() === 'error') problems.push(`console: ${m.text()}`);
	});
	page.on('pageerror', (e) => problems.push(`exception: ${e.message}`));
	page.on('requestfailed', (r) => problems.push(`request failed: ${r.url()}`));
	const res = await page.goto(at(path));
	expect(res?.status(), path).toBe(200);
	await page.waitForLoadState('networkidle');
	return problems;
}

for (const path of ROUTES) {
	test(`route ${path}`, async ({ page }) => {
		const problems = await open(page, path);
		await expect(page.locator('h1')).toHaveCount(1);
		await expect(page.locator('h1')).not.toBeEmpty();
		await expect(page.getByRole('navigation', { name: 'Main' })).toBeVisible();
		const overflow = await page.evaluate(
			() => document.documentElement.scrollWidth - document.documentElement.clientWidth
		);
		expect(overflow, 'horizontal page scroll').toBeLessThanOrEqual(1);
		const sameTab = await page.evaluate(() =>
			[...document.querySelectorAll<HTMLAnchorElement>('a[href]')]
				.filter((a) => a.protocol.startsWith('http') && a.origin !== location.origin)
				.filter((a) => a.target !== '_blank' || !a.relList.contains('noopener'))
				.map((a) => a.href)
		);
		expect(sameTab, 'external links without target=_blank rel=noopener').toEqual([]);
		expect(problems).toEqual([]);
	});
}

test('every detail page links back to its overview', async ({ page }) => {
	const labels: Record<string, string> = { datasets: 'tasks', splits: 'splits', models: 'models' };
	for (const path of ROUTES.filter((r) => r.split('/').length === 3)) {
		const section = path.split('/')[1]!;
		await page.goto(at(path));
		const back = page.getByRole('link', { name: `All ${labels[section]}` });
		await expect(back, path).toHaveAttribute('href', new RegExp(`/${section}$`));
	}
});

test('overview shows the headline of the top model', async ({ page }) => {
	await open(page, '/');
	const row = page.locator('tr', { hasText: top.name }).first();
	await expect(row).toContainText(fmt(top.ood_nmae));
});

test('each model page shows its headline with the CI', async ({ page }) => {
	for (const m of lb.models) {
		await open(page, `/models/${m.name}`);
		await expect(page.locator('main')).toContainText(fmtCi(m.ood_nmae, m.ci.ood_nmae));
	}
});

test('each task page shows its per-task OOD nMAE', async ({ page }) => {
	for (const d of lb.datasets) {
		await open(page, `/datasets/${d.name}`);
		for (const r of lb.by_dataset.filter((x) => x.dataset === d.name))
			await expect(page.locator('main')).toContainText(fmtCi(r.ood_nmae, r.ci.ood_nmae));
	}
});

test('compare fetches the parity panels of a newly selected model', async ({ page }) => {
	const problems = await open(page, '/compare');
	// the page preselects the three best models; add one that is not among them
	const preselected = [...lb.models]
		.sort((a, b) => a.rank - b.rank)
		.slice(0, 3)
		.map((m) => m.name);
	const pick = meta.order.models.find((m) => !preselected.includes(m))!;
	const json = page.waitForResponse((r) => r.url().endsWith(`/data/parity/${pick}.json`));
	await page.getByRole('button', { name: new RegExp(`^${pick}`) }).click();
	expect((await json).status()).toBe(200);
	await expect(page).toHaveURL(new RegExp(`models=.*${pick}`));
	await expect(page.locator('#parity figure', { hasText: pick })).toBeVisible();
	await expect(page.locator('#parity')).not.toContainText('Could not load');
	expect(problems).toEqual([]);
});

test('parity plots are binned from the raw points and rebinned finer when zoomed', async ({
	page
}) => {
	const problems = await open(page, `/models/${top.name}`);
	const parity = page.locator('#parity');
	const legend = parity.locator('.legend-row .mono');
	const across = async () => Number((await legend.textContent())!.match(/(\d+) bins across/)![1]);
	// ~10 px hexagons in ~130 px plots: about 14 across instead of the exported 40
	await expect(legend).not.toContainText(' 40 bins across');
	const start = await across();
	expect(start).toBeLessThan(40);
	await parity.getByRole('button', { name: 'Zoom in' }).click();
	await parity.getByRole('button', { name: 'Zoom in' }).click();
	await expect.poll(across).toBeGreaterThan(start);
	await parity.locator('figure svg').first().click();
	await expect(page.locator('dialog[open] svg')).toBeVisible();
	await expect(page.locator('dialog[open] .legend-row')).toContainText('bins across');
	await page.keyboard.press('Escape');
	await expect(page.locator('dialog[open]')).toHaveCount(0);
	await parity.getByRole('button', { name: 'Reset' }).click();
	await expect.poll(across).toBe(start);
	expect(problems).toEqual([]);
});

test('every chart panel switches to its table view', async ({ page }) => {
	await open(page, `/models/${top.name}`);
	const panels = page.locator('section.panel:has(button:text-is("Table"))');
	const n = await panels.count();
	expect(n).toBeGreaterThan(3);
	for (let i = 0; i < n; i++) {
		const panel = panels.nth(i);
		await panel.getByRole('button', { name: 'Table' }).click();
		await expect(panel.locator('table.data')).toBeVisible();
	}
});
