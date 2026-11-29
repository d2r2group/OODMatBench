import { error } from '@sveltejs/kit';

import { diagnostics, leaderboard } from '$lib/server/data';
import type { RunCell } from '$lib/charts';
import { splitSizes, taskRanking } from '$lib/detail';

export const entries = () => leaderboard.datasets.map((d) => ({ name: d.name }));

export const load = async ({ params, parent }) => {
	const { meta } = await parent();
	const dataset = leaderboard.datasets.find((d) => d.name === params.name);
	if (!dataset) error(404, `no task ${params.name}`);
	const results: RunCell[] = leaderboard.results
		.filter((r) => r.dataset === dataset.name)
		.map((r) => ({
			dataset: r.dataset,
			split: r.split,
			model: r.model,
			duplicate_of: r.duplicate_of,
			test: r.test,
			worse_than_dummy: r.worse_than_dummy,
			test_ci: r.test_ci,
			n_fallback: r.n_fallback,
			coverage: r.coverage
		}));
	return {
		dataset,
		models: leaderboard.models.map((m) => ({ name: m.name, input: m.input })),
		results,
		ranking: taskRanking(leaderboard, meta, dataset.name),
		sizes: splitSizes(diagnostics.split_stats, meta, dataset.name)
	};
};
