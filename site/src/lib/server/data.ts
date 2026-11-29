// The site's data, read at build time from src/lib/data/ (written by `make sitedata` from
// results/). Server-only ($lib/server): pages get the part they need from their `load`, so the
// prerendered HTML carries only that and no page ships the whole export to the browser. The
// per-model parity and element files are read only by the pages that need them.

import caveatsJson from '../data/caveats.json';
import diagnosticsJson from '../data/diagnostics.json';
import heldOutJson from '../data/held_out.json';
import inputJson from '../data/input.json';
import leaderboardJson from '../data/leaderboard.json';
import matbenchJson from '../data/matbench.json';
import metaJson from '../data/meta.json';
import modelsJson from '../data/models.json';
import overfitJson from '../data/overfit.json';
import ranksJson from '../data/ranks.json';
import valTestJson from '../data/val_test.json';
import type {
	Caveats,
	Diagnostics,
	ElementFile,
	HeldOut,
	InputRow,
	Leaderboard,
	MatbenchRow,
	Meta,
	ModelCard,
	OverfitRun,
	ParityFile,
	Ranks,
	ValTest
} from '../types';

export const meta = metaJson as unknown as Meta;
export const leaderboard = leaderboardJson as unknown as Leaderboard;
export const ranks = ranksJson as unknown as Ranks;
export const inputGroups = inputJson as unknown as InputRow[];
export const valTest = valTestJson as unknown as ValTest;
export const diagnostics = diagnosticsJson as unknown as Diagnostics;
export const heldOut = heldOutJson as unknown as HeldOut[];
export const overfit = overfitJson as unknown as OverfitRun[];
export const matbench = matbenchJson as unknown as MatbenchRow[];
export const modelCards = modelsJson as unknown as ModelCard[];
export const caveats = caveatsJson as unknown as Caveats;

const parityFiles = import.meta.glob<ParityFile>('../data/parity/*.json', { import: 'default' });
const elementFiles = import.meta.glob<ElementFile>('../data/elements/*.json', {
	import: 'default'
});

async function load<T>(files: Record<string, () => Promise<T>>, name: string): Promise<T> {
	const file = files[`../data/${name}.json`];
	if (!file) throw new Error(`no site data file ${name}.json`);
	return file();
}

/** Hexbin parity panels of `model`. */
export const loadParity = (model: string) => load(parityFiles, `parity/${model}`);
/** Per-element errors of `model`, or over every model (`mean`). */
export const loadElements = (model: string) => load(elementFiles, `elements/${model}`);
