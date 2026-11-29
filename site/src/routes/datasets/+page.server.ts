import { leaderboard } from '$lib/server/data';
import { bySize } from '$lib/charts';
import { bestPerDataset } from '$lib/transforms';

export const load = async ({ parent }) => {
	const { meta } = await parent();
	return {
		datasets: bySize(leaderboard.datasets),
		best: bestPerDataset(leaderboard, meta.order.models)
	};
};
