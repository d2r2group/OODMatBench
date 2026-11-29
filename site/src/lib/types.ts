// Types of the files `make sitedata` writes to src/lib/data/ (layout: `oodmatbench.sitedata`,
// leaderboard: `oodmatbench.leaderboard`, schemas/leaderboard.schema.json). Missing values are null.

import type { Ci, Duplicate, Input, ModelMetadata } from './schema.gen';

// The leaderboard (and model metadata) types are generated from the JSON Schemas (schema.gen.ts).
export type {
	ByDataset,
	BySplit,
	Ci,
	Dataset,
	Difference,
	Duplicate,
	Input,
	Leaderboard,
	ModelMetadata,
	ModelSummary,
	RankCi,
	Run,
	TestMetrics,
	ValMetrics
} from './schema.gen';

export interface SplitInfo {
	name: string;
	label: string;
	holds_out: string;
	group: string;
	difficulty: number | null;
	/** The tasks its averages run over (a duplicate split leaves its task out). */
	datasets: string[];
}

/** A cell with few held-out groups: its CI covers material sampling only. */
export interface FewGroupCell {
	dataset: string;
	split: string;
	n_groups: number;
}

/** `caveats.json` (`oodmatbench.views`): what the CIs leave out and what moves the headline. */
export interface Caveats {
	/** The duplicate split as a retraining check: per model, nMAE on the original and duplicate. */
	retrain: {
		dataset: string;
		split: string;
		duplicate_of: string;
		model: string;
		nmae: [number, number];
		ci: [Ci, Ci];
		ratio: number;
		separated: boolean;
		/** Half the original's CI width ÷ its nMAE. */
		halfwidth: number;
	}[];
	retrain_median: number | null;
	retrain_halfwidth_median: number | null;
	/** Test sets of one task that (nearly) contain each other. */
	nested: {
		dataset: string;
		splits: [string, string];
		n_test: [number, number];
		n_shared: number;
	}[];
	headline: {
		worst: {
			dataset: string;
			split: string;
			model: string;
			nmae: number;
			r2: number;
			mean: number;
			mean_without: number;
			rank_without: number;
		};
		median_order: string[];
		swaps: [string, string][];
		n_worse_than_dummy: number;
		n_worse_in_aggregates: number;
		dummy_nmae: [number, number];
	};
}

export interface Meta {
	site_data_version: number;
	package_version: string;
	leaderboard_schema_version: number;
	benchmark_version: string;
	headline: string;
	order: { models: string[]; datasets: string[]; splits: string[] };
	colors: {
		models: Record<string, string>;
		splits: Record<string, string>;
		inputs: Record<string, string>;
		duplicate: string;
	};
	markers: Record<string, string>;
	ratio_ticks: number[];
	duplicate_mark: string;
	duplicates: (Duplicate & { note: string })[];
	splits: SplitInfo[];
	split_groups: { name: string; label: string; note: string }[];
	/** Task -> materials left out of every split (`all`) and of single splits' sets (`split`, in
	 * the `splits` named). */
	excluded: Record<string, { all: number; split: number; splits: string[] }>;
	few_groups_max: number;
	few_groups: FewGroupCell[];
	periodic: {
		positions: Record<string, [number, number]>;
		n_rows: number;
		n_cols: number;
		f_row: number;
		f_gap: number;
	};
}

/** `ranks.json`: `group` is a split or "all OOD" (the headline). */
export interface Ranks {
	ranks: { model: string; group: string; rank: number; lo: number; hi: number; p_rank: number }[];
	tau: { group: string; estimate: number; lo: number; hi: number; p: number }[];
}

export interface InputRow {
	group: string;
	model: string;
	metric: string;
	estimate: number;
	lo: number;
	hi: number;
	p: number | null;
}

export interface ValTest {
	runs: {
		dataset: string;
		split: string;
		model: string;
		val: number;
		test: number;
		ratio: number;
	}[];
	agreement: { dataset: string; split: string; tau: number | null }[];
}

export interface DiagnosticCell {
	dataset: string;
	split: string;
	value: number;
	lo: number;
	hi: number;
	n_models: number;
	test_val_ratio: number | null;
	target_w1_mad: number | null;
	test_rarest_element_train_fraction: number | null;
}

export interface Diagnostics {
	cells: DiagnosticCell[];
	spearman: Record<string, number>;
	split_stats: Record<string, string | number | null>[];
}

export interface HeldOut {
	dataset: string;
	split: string;
	n_groups: number;
	n_test: number;
	groups: [string, number][];
}

export interface OverfitRun {
	dataset: string;
	split: string;
	model: string;
	test: number;
	source: 'recomputed' | 'reported';
	train: number;
	ratio: number;
}

export type MatbenchRow = Record<string, string | number | null>;

export interface ParityPanel {
	lo: number;
	hi: number;
	gridsize: number;
	n_test: number;
	n_outside: number;
	/** [lo, hi] is the target range widened by `pad` of it on each side. */
	pad: number;
	sx: number;
	sy: number;
	bins: [number, number, number][];
}
/** `parity-points/index.json`: dataset -> split -> [offset, n_test] into the `.f32` files. */
export type ParityPointsIndex = Record<string, Record<string, [number, number]>>;
/** `parity/<model>.json`: dataset -> split -> panel. */
export type ParityFile = Record<string, Record<string, ParityPanel>>;

export interface ElementMaps {
	random: Record<string, number>;
	delta: Record<string, Record<string, number>>;
	held_out?: Record<string, string[]>;
}
/** `elements/<model>.json` and `elements/mean.json`: dataset -> maps. */
export type ElementFile = Record<string, ElementMaps>;

/** `models.json`: a model's card (the `metadata.yml` fields shown on the site, dates as ISO
 * strings) and the summed training time of its runs (null when none was recorded). */
export type ModelCard = Pick<
	ModelMetadata,
	| 'name'
	| 'input'
	| 'submitted_by'
	| 'description'
	| 'model_code'
	| 'training_code'
	| 'paper'
	| 'license'
	| 'date'
	| 'training_data'
	| 'tuning'
	| 'config'
	| 'matbench'
	| 'n_params'
	| 'hardware'
	| 'verified'
> & {
	train_time_s: number | null;
	n_runs: number;
	n_runs_timed: number;
	/** `predictions.missing`: 'none' or which materials are skipped and why. */
	missing: string;
	/** Test IDs given the train-mean fallback over the model's cells. */
	fallback: { n: number; max: number; cells: number; n_cells: number; coverage_min: number };
};
