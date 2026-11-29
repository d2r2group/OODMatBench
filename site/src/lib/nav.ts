// Top navigation (site/DESIGN.md §4), in display order.
export const NAV = [
	{ href: '/', label: 'Overview' },
	{ href: '/explore', label: 'Explore' },
	{ href: '/datasets', label: 'Tasks' },
	{ href: '/splits', label: 'Splits' },
	{ href: '/models', label: 'Models' },
	{ href: '/compare', label: 'Compare' },
	{ href: '/submit', label: 'Submit' },
	{ href: '/about', label: 'About' }
] as const;

export type NavHref = (typeof NAV)[number]['href'];

/** Whether the page of route id `route` (e.g. `/datasets/[name]`) is in the section of `href`. */
export function isActive(href: NavHref, route: string): boolean {
	return href === '/' ? route === '/' : route === href || route.startsWith(`${href}/`);
}
