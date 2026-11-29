<script lang="ts">
	import { asset, resolve } from '$app/paths';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import { ALL_OOD } from '$lib/charts';
	import { bibtex, RELEASE } from '$lib/release';
	import { CI_SCOPE, fmt, fmtCi } from '$lib/transforms';

	// About (DESIGN.md §4): what OOD means here, the metrics, what the CIs leave out and what the
	// headline measures (numbers from caveats.json and ranks.json), downloads, licences, citation.
	let { data } = $props();
	const { meta, tau, caveats: c } = $derived(data);
	const h = $derived(c.headline);

	const pct = (ratio: number) => `${Math.round((ratio - 1) * 100)} %`;
	const list = (xs: string[]) =>
		xs.length <= 2 ? xs.join(' and ') : `${xs.slice(0, -1).join(', ')}, and ${xs.at(-1)}`;
	const count = (n: number) => n.toLocaleString('en-US');

	// Retraining: the duplicate split's two runs of each model.
	const retrainMax = $derived(
		c.retrain.length ? c.retrain.reduce((a, b) => (b.ratio > a.ratio ? b : a)) : null
	);
	const nSeparated = $derived(c.retrain.filter((r) => r.separated).length);
	// Few-group cells by number of groups: "crystalsys on jdft2d, log_gvrh; sgnum on perovskites".
	const fewText = $derived(
		[...new Set(meta.few_groups.map((f) => f.n_groups))]
			.sort((a, b) => a - b)
			.map((n) => {
				const cells = meta.few_groups.filter((f) => f.n_groups === n);
				const splits = [...new Set(cells.map((f) => f.split))];
				const where = splits
					.map((s) => `${s} on ${list(cells.filter((f) => f.split === s).map((f) => f.dataset))}`)
					.join('; ');
				const words = ['zero', 'one', 'two', 'three', 'four', 'five'];
				return `${words[n] ?? n} group${n === 1 ? '' : 's'}: ${where}`;
			})
	);
	const nestedText = $derived(
		c.nested.map((x) => {
			const [a, b] = x.splits;
			const small = Math.min(...x.n_test);
			const inner = x.n_test[0] <= x.n_test[1] ? a : b;
			const outer = inner === a ? b : a;
			return x.n_shared === small
				? `${x.dataset} ${inner} lies within ${outer} (${count(small)} of ${count(small)} test materials)`
				: `${x.dataset} ${inner} and ${outer} share ${count(x.n_shared)} of ${count(small)} test materials`;
		})
	);

	// The headline vs the random-split ranking, and the OOD split that reorders it most.
	const tauAll = $derived(tau.find((t) => t.group === ALL_OOD));
	const tauMin = $derived(
		tau
			.filter((t) => t.group !== ALL_OOD)
			.reduce<(typeof tau)[number] | null>((a, b) => (a && a.estimate <= b.estimate ? a : b), null)
	);
	const fmtTau = (t: { estimate: number; lo: number; hi: number }) =>
		fmtCi(t.estimate, [t.lo, t.hi], 2);
	const bib = $derived(bibtex(meta.benchmark_version));
</script>

<PageIntro
	title="About"
	lead="OODMatBench measures how much the error of materials property models grows when the test materials come from chemical or structural groups the model never saw in training."
/>

<div class="prose">
	<section class="panel">
		<h2>What out of distribution means here</h2>
		<p>
			Each Matbench task is split with <a
				href="https://doi.org/10.1039/d4dd00250d"
				target="_blank"
				rel="noopener noreferrer"
			>
				MatFold
			</a>
			into one 70/10/20 train/validation/test holdout per split type. The
			<a href={resolve('/splits/[name]', { name: 'random' })}>random</a> split is the in-distribution
			reference; every other split holds out whole groups (compositions, chemical systems, space groups,
			point groups, crystal systems, elements, periodic-table groups) from training, so the test set contains
			only materials from unseen groups. Validation sets are random by design, so model selection and
			early stopping used in-distribution data.
		</p>
		<p>
			Each split is a single holdout: the results describe these held-out groups (listed on each
			split's page), not every possible choice of groups.
		</p>
	</section>

	<section class="panel">
		<h2>Metrics</h2>
		<dl>
			<dt>nMAE</dt>
			<dd>
				Test MAE ÷ the task's MAD (mean absolute deviation of the target over the task's materials),
				the scaling of Matbench's "scaled errors". Always predicting the mean training target scores
				≈ 1 ({fmt(h.dummy_nmae[0], 2)}–{fmt(h.dummy_nmae[1], 2)} across cells, because the test targets
				shift away from the training targets).
			</dd>
			<dt>Headline: OOD nMAE</dt>
			<dd>
				The nMAE averaged (arithmetic mean) over tasks × OOD splits, each cell weighted equally. The
				median over the same cells is shown next to it as a robustness view.
			</dd>
			<dt>Degradation</dt>
			<dd>
				A model's OOD test MAE ÷ its own random-split test MAE on the same task; averaged
				geometrically. ×1 = no loss out of distribution.
			</dd>
			<dt>R²</dt>
			<dd>Test R², the absolute accuracy next to the degradation; averaged by the median.</dd>
			<dt id="cis">Bootstrap CIs</dt>
			<dd>
				{CI_SCOPE} They come from resampling the test set 1000 times (a group bootstrap: the held-out
				groups, then their materials); see <a href="#uncertainty">Uncertainty</a> for what they
				leave out. Ranks come with 95 % rank intervals, the ranks a model takes in 95 % of the
				resamples. Whether two models differ is shown by the paired bootstrap of their difference (<a
					href={resolve('/compare')}
				>
					Compare
				</a>), not by overlapping CIs.
			</dd>
			<dt>Duplicate split</dt>
			<dd>
				{#each meta.duplicates as d (d.dataset + d.split)}{d.note}{/each}: shown greyed out ({meta.duplicate_mark}),
				never part of an aggregate.
			</dd>
		</dl>
	</section>

	<section class="panel" id="uncertainty">
		<h2>Uncertainty</h2>
		<p>
			Every model was trained once per task and split, and the CIs resample only the test set. Three
			effects are larger or not counted:
		</p>
		<ul>
			{#if retrainMax}
				{@const d = c.retrain[0]!}
				<li>
					<b>Training noise.</b> The duplicate {d.dataset}
					{d.split} split shares the test set and the pool of training and validation materials with {d.duplicate_of};
					only the random validation draw differs. Retraining on it changes a model's test nMAE by
					up to {pct(retrainMax.ratio)} ({retrainMax.model}: {fmt(retrainMax.nmae[0])} vs {fmt(
						retrainMax.nmae[1]
					)}), by a median of {pct(c.retrain_median ?? 1)} over models, against CI half-widths of about
					±{Math.round((c.retrain_halfwidth_median ?? 0) * 100)} %; for {nSeparated} of {c.retrain
						.length}
					models the two CIs do not overlap. The gap combines the training seed and the validation draw.
				</li>
			{/if}
			{#if meta.few_groups.length}
				<li>
					<b>Few held-out groups.</b>
					{meta.few_groups.length} OOD cells have at most {meta.few_groups_max} held-out groups ({fewText.join(
						'; '
					)}). Their CI is (nearly) a plain resampling of materials and says nothing about which
					group was held out; they are marked ‡ on the split pages and in the heatmap.
				</li>
			{/if}
			{#if c.nested.length}
				<li>
					<b>Nested test sets.</b>
					{nestedText.join('; ')}. The aggregate CIs resample the cells independently, so they are
					somewhat too narrow.
				</li>
			{/if}
		</ul>
	</section>

	<section class="panel" id="headline">
		<h2>What the headline measures</h2>
		{#if tauAll}
			<p>
				The headline ranking equals the random-split ranking (Kendall τ<sub>b</sub> = {fmtTau(
					tauAll
				)}), so it mostly reflects overall accuracy rather than OOD-specific behaviour. That shows
				in the degradation and in the per-split ranks{#if tauMin}, which reorder most on {tauMin.group}
					(τ<sub>b</sub> = {fmtTau(tauMin)}){/if} (<a href={resolve('/explore')}>Explore</a>).
			</p>
		{/if}
		<p>
			The mean over cells is sensitive to single blow-ups on small tasks. One cell, {h.worst.model} on
			{h.worst.dataset}
			{h.worst.split} (nMAE {fmt(h.worst.nmae, 2)}, R² {fmt(h.worst.r2, 1)}), moves its headline
			from
			{fmt(h.worst.mean_without)} to {fmt(h.worst.mean)}. By the median over cells (on the
			<a href={resolve('/models')}>Models</a> page), the order of the models is {h.median_order.join(
				', '
			)}{#if h.swaps.length}; only {list(h.swaps.map(([a, b]) => `${a}/${b}`))} swap places relative to
				the headline{/if}. {h.n_worse_than_dummy} test cells ({h.n_worse_in_aggregates} of them in the
			aggregates) have a higher MAE than always predicting the mean training target; the heatmap outlines
			them. The headline stays the mean, because it should expose such failures.
		</p>
	</section>

	<section class="panel" id="downloads">
		<h2>Downloads and licences</h2>
		<ul>
			<li>
				<a href={asset('/downloads/leaderboard.json')} download>leaderboard.json</a>: every
				aggregate, CI, rank and per-cell result shown on this site
			</li>
			<li>
				<a href={asset('/downloads/metrics.csv')} download>metrics.csv</a>: validation and test
				metrics of every run
			</li>
			<li>
				Splits and predictions: {#if RELEASE.zenodoDoi}<a
						href="https://doi.org/{RELEASE.zenodoDoi}"
						target="_blank"
						rel="noopener noreferrer"
					>
						doi:{RELEASE.zenodoDoi}
					</a>{:else}Zenodo record to follow{/if}
			</li>
		</ul>
		<p>
			Code: MIT licence. Splits, predictions and results: CC BY 4.0. Results are versioned with the
			benchmark (this is {meta.benchmark_version}); v1 and v2 results are not comparable, since v2
			regenerates the splits and retrains every model with its Matbench settings.
		</p>
	</section>

	<section class="panel">
		<h2>Cite</h2>
		<p><i>{RELEASE.paperTitle}</i>. In preparation.</p>
		<pre class="bib"><code>{bib}</code></pre>
		<ul>
			<li>
				Paper: {#if RELEASE.paperUrl}<a
						href={RELEASE.paperUrl}
						target="_blank"
						rel="noopener noreferrer"
					>
						{RELEASE.paperUrl}
					</a>{:else}not yet published{/if}
			</li>
			<li>
				Code: {#if RELEASE.repoUrl}<a
						href={RELEASE.repoUrl}
						target="_blank"
						rel="noopener noreferrer"
					>
						{RELEASE.repoUrl}
					</a>{:else}public repository to follow{/if}
			</li>
			<li>
				Benchmark {meta.benchmark_version} · package {meta.package_version} · leaderboard schema {meta.leaderboard_schema_version}
			</li>
		</ul>
		<p>
			Built on <a
				href="https://matbench.materialsproject.org/"
				target="_blank"
				rel="noopener noreferrer"
			>
				Matbench
			</a>
			(Dunn et al., npj Comput. Mater. 6, 138, 2020) and
			<a href="https://doi.org/10.1039/d4dd00250d" target="_blank" rel="noopener noreferrer">
				MatFold
			</a> (Witman and Schindler, Digital Discovery, 2025).
		</p>
		<img class="logo light-only" src={asset('/logo/logo.svg')} alt="OODMatBench" />
		<img class="logo dark-only" src={asset('/logo/logo-dark.svg')} alt="OODMatBench" />
	</section>
</div>

<style>
	.prose {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 20px;
		max-width: 860px;
	}
	h2 {
		margin: 0 0 8px;
		font-size: 18px;
		font-weight: 600;
	}
	p {
		margin: 0 0 10px;
	}
	dl {
		display: grid;
		grid-template-columns: minmax(120px, auto) 1fr;
		gap: 8px 16px;
		margin: 0;
	}
	dt {
		font-weight: 600;
	}
	dd {
		margin: 0;
		color: var(--ink-2);
	}
	ul {
		margin: 0 0 10px;
		padding-left: 20px;
	}
	li {
		margin-bottom: 6px;
	}
	.bib {
		margin: 0 0 10px;
		padding: 10px 12px;
		overflow-x: auto;
		border: 1px solid var(--line);
		border-radius: 8px;
		background: var(--surface-2);
		font-size: 12px;
	}
	.logo {
		height: 64px;
		margin-top: 8px;
	}
	@media (max-width: 560px) {
		dl {
			grid-template-columns: 1fr;
		}
	}
</style>
