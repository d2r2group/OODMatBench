import { describe, expect, it } from 'vitest';

import { isActive, NAV } from './nav';

describe('navigation', () => {
	it('marks the section of a route', () => {
		expect(isActive('/', '/')).toBe(true);
		expect(isActive('/', '/explore')).toBe(false);
		expect(isActive('/datasets', '/datasets/[name]')).toBe(true);
		expect(isActive('/datasets', '/datasetsfoo')).toBe(false);
	});

	it('lists the pages of the design brief', () => {
		expect(NAV.map((n) => n.label)).toEqual([
			'Overview',
			'Explore',
			'Tasks',
			'Splits',
			'Models',
			'Compare',
			'Submit',
			'About'
		]);
	});
});
