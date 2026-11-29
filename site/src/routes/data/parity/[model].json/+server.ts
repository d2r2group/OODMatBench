import { error, json } from '@sveltejs/kit';

import { leaderboard, loadParity } from '$lib/server/data';

// Prerendered static JSON of a model's parity panels, fetched by the compare page when the
// selection changes (so the page does not ship every model's panels).
export const prerender = true;
export const entries = () => leaderboard.models.map((m) => ({ model: m.name }));

export const GET = async ({ params }) => {
	if (!leaderboard.models.some((m) => m.name === params.model)) error(404, 'no such model');
	return json(await loadParity(params.model));
};
