import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { generate, OUT } from '../../scripts/schema-types.js';

describe('schema types', () => {
	it('schema.gen.ts is generated from the current schemas (npm run types)', async () => {
		expect(readFileSync(OUT, 'utf8')).toBe(await generate());
	});
});
