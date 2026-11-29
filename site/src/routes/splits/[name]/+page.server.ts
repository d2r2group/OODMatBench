import { error } from '@sveltejs/kit';

import { diagnostics, heldOut, leaderboard } from '$lib/server/data';
import { heldOutGroups, splitTasks } from '$lib/detail';

export const entries = () => leaderboard.splits.map((s) => ({ name: s.name }));

export const load = async ({ params, parent }) => {
	const { meta } = await parent();
	const split = meta.splits.find((s) => s.name === params.name);
	if (!split) error(404, `no split ${params.name}`);
	return {
		split,
		models: leaderboard.models.map((m) => ({ name: m.name, input: m.input })),
		bySplit: leaderboard.by_split.filter((b) => b.split === split.name),
		tasks: splitTasks(diagnostics.split_stats, diagnostics.cells, meta, split.name),
		held: heldOutGroups(heldOut, meta, split.name),
		cells: diagnostics.cells,
		spearman: diagnostics.spearman
	};
};
