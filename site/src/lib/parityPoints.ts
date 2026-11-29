// Raw parity points (`parity-points/`, written by `oodmatbench.sitedata`), fetched when a parity
// grid loads and binned in the browser at each view's gridsize. Fetches and bins are cached until
// the page reloads.

import { asset } from '$app/paths';

import { hexBins } from './transforms';
import type { ParityPanel, ParityPointsIndex } from './types';

type Bins = [number, number, number][];

const files = new Map<string, Promise<Float32Array>>();
let index: Promise<ParityPointsIndex> | undefined;
const bins = new Map<string, Bins>();

function get(path: string): Promise<Response> {
	return fetch(asset(`/parity-points/${path}` as `/${string}`)).then((r) => {
		if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
		return r;
	});
}

function f32(path: string): Promise<Float32Array> {
	let f = files.get(path);
	if (!f) {
		f = get(path).then(async (r) => new Float32Array(await r.arrayBuffer()));
		f.catch(() => files.delete(path));
		files.set(path, f);
	}
	return f;
}

/** The test targets and `model`'s predictions of (dataset, split). */
export async function loadPoints(
	dataset: string,
	model: string,
	split: string
): Promise<{ t: Float32Array; p: Float32Array }> {
	index ??= get('index.json').then((r) => r.json());
	index.catch(() => (index = undefined));
	const [idx, t, p] = await Promise.all([
		index,
		f32(`${dataset}/true.f32`),
		f32(`${dataset}/${model}.f32`)
	]);
	const slice = idx[dataset]?.[split];
	if (!slice) throw new Error(`no parity points for ${dataset}/${split}`);
	const [o, n] = slice;
	return { t: t.subarray(o, o + n), p: p.subarray(o, o + n) };
}

/** Hexbins of loaded points on `panel`'s extent at `gridsize` (cached under `key`). */
export function rebin(
	key: string,
	pts: { t: Float32Array; p: Float32Array },
	panel: ParityPanel,
	gridsize: number
): Bins {
	const k = `${key}@${gridsize}`;
	let b = bins.get(k);
	if (!b) {
		b = hexBins(pts.t, pts.p, panel.lo, panel.hi, gridsize);
		bins.set(k, b);
	}
	return b;
}
