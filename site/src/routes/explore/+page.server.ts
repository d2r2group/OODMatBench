import { diagnostics, inputGroups, leaderboard, ranks, valTest } from '$lib/server/data';
import type { RunCell } from '$lib/charts';

// Only the fields the Explore charts read, so the prerendered page stays small.
export const load = () => {
	const results: RunCell[] = leaderboard.results.map((r) => ({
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
		models: leaderboard.models.map((m) => ({ name: m.name, input: m.input })),
		by_split: leaderboard.by_split,
		datasets: leaderboard.datasets,
		results,
		ranks,
		inputGroups,
		agreement: { agreement: valTest.agreement },
		diagnostics: { cells: diagnostics.cells, spearman: diagnostics.spearman }
	};
};
