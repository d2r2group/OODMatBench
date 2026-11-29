import { leaderboard, modelCards } from '$lib/server/data';
import { byRank } from '$lib/transforms';

export const load = async ({ parent }) => {
	const { meta } = await parent();
	const cards = Object.fromEntries(modelCards.map((c) => [c.name, c]));
	return {
		ranked: byRank(leaderboard, meta.order.models).map((m) => ({
			...m,
			description: cards[m.name]?.description ?? ''
		}))
	};
};
