import { leaderboard } from '$lib/server/data';
import { bySize, profileTakeaway } from '$lib/charts';
import { bestPerDataset, byRank, facts } from '$lib/transforms';

export const load = async ({ parent }) => {
	const { meta } = await parent();
	const lb = { models: leaderboard.models, by_split: leaderboard.by_split };
	return {
		facts: facts(leaderboard),
		ranked: byRank(leaderboard, meta.order.models).filter((m) => !m.external_data),
		external: byRank(leaderboard, meta.order.models).filter((m) => m.external_data),
		lb,
		takeaway: profileTakeaway(lb, meta),
		datasets: bySize(leaderboard.datasets),
		best: bestPerDataset(leaderboard, meta.order.models)
	};
};
