import { error } from '@sveltejs/kit';

import {
	leaderboard,
	loadElements,
	loadParity,
	matbench,
	modelCards,
	overfit,
	valTest
} from '$lib/server/data';
import { matbenchRatios, overfitSummary, valTestRuns } from '$lib/detail';

export const entries = () => leaderboard.models.map((m) => ({ name: m.name }));

export const load = async ({ params, parent }) => {
	const { meta } = await parent();
	const summary = leaderboard.models.find((m) => m.name === params.name);
	const card = modelCards.find((c) => c.name === params.name);
	if (!summary || !card) error(404, `no model ${params.name}`);
	const model = summary.name;
	const [parity, elements, mean] = await Promise.all([
		loadParity(model),
		loadElements(model),
		loadElements('mean')
	]);
	const held = Object.fromEntries(
		Object.entries(mean).map(([d, maps]) => [d, maps.held_out ?? {}])
	);
	return {
		summary,
		card,
		// models ranked together with this one (external-data models are ranked apart)
		poolSize: leaderboard.models.filter((m) => m.external_data === summary.external_data).length,
		datasets: leaderboard.datasets,
		bySplit: leaderboard.by_split.filter((b) => b.model === model),
		mae: leaderboard.results
			.filter((r) => r.model === model)
			.map((r) => ({ dataset: r.dataset, split: r.split, mae: r.test.mae })),
		overfit: overfitSummary(overfit, meta, model),
		matbench: matbench.filter((r) => r.model === model),
		matbenchRatios: matbenchRatios(matbench, meta, model),
		valTest: valTestRuns(valTest, meta, model),
		parity,
		elements,
		held
	};
};
