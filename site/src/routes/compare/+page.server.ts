import { leaderboard, loadParity } from '$lib/server/data';
import { byRank, oodSplits } from '$lib/transforms';

/** Default selection: the three best models by headline rank. */
const N_DEFAULT = 3;
/** Default parity task (as Fig. S7). */
const PARITY_TASK = 'log_kvrh';

export const load = async ({ parent }) => {
	const { meta } = await parent();
	const selected = byRank(leaderboard, meta.order.models)
		.slice(0, N_DEFAULT)
		.map((m) => m.name);
	const task = meta.order.datasets.includes(PARITY_TASK) ? PARITY_TASK : meta.order.datasets[0]!;
	const split = oodSplits(meta).at(-1) ?? 'random';
	const files = await Promise.all(selected.map((m) => loadParity(m)));
	return {
		models: leaderboard.models.map((m) => ({ name: m.name, input: m.input, rank: m.rank })),
		bySplit: leaderboard.by_split,
		differences: leaderboard.differences,
		datasets: leaderboard.datasets,
		mae: leaderboard.results.map((r) => ({
			dataset: r.dataset,
			split: r.split,
			model: r.model,
			mae: r.test.mae
		})),
		selected,
		parityDefault: {
			task,
			split,
			panels: Object.fromEntries(selected.map((m, i) => [m, files[i]?.[task]?.[split]]))
		}
	};
};
