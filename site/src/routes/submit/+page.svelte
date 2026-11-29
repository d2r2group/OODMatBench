<script lang="ts">
	import { resolve } from '$app/paths';
	import PageIntro from '$lib/components/PageIntro.svelte';
	import { RELEASE } from '$lib/release';

	// Submit (DESIGN.md §3 "How to use"): the submission guide, following CONTRIBUTING.md at the
	// repository root (keep the two in step).
	let { data } = $props();
	const meta = $derived(data.meta);
	const nFiles = $derived(meta.order.datasets.length * meta.order.splits.length);
	const contributing = $derived(
		RELEASE.repoUrl ? `${RELEASE.repoUrl.replace(/\/$/, '')}/blob/main/CONTRIBUTING.md` : null
	);
</script>

<PageIntro
	title="Submit"
	lead="How to add a model by pull request: its predictions on the canonical validation and test sets of every task and split, and a metadata file. The scores are recomputed from the predictions by the same code that scores the models shown here."
/>

<div class="prose">
	<aside class="closed" role="note">
		<b>Submissions are not accepted yet.</b> OODMatBench is in beta; submissions open once the accompanying
		paper is published. Until then, this page describes the procedure so that a model can be prepared
		for it.
	</aside>

	<p>
		A submission is a pull request that adds one directory, <code>models/&lt;name&gt;/</code>, with
		a metadata file and {nFiles} prediction files. The name is the one the leaderboard shows: letters,
		digits and <code>. _ + -</code>, at most 64 characters, not taken by a listed model (ignoring
		letter case). The full guide is
		{#if contributing}<a href={contributing} target="_blank" rel="noopener noreferrer">
				<code>CONTRIBUTING.md</code>
			</a>{:else}<code> CONTRIBUTING.md </code>{/if} in the {RELEASE.repoUrl
			? 'repository'
			: 'public repository (to follow)'}.
	</p>

	<section class="panel">
		<h2>1. Train on the splits</h2>
		<p>
			Train one model per task and split ({meta.order.datasets.length} tasks ×
			{meta.order.splits.length} splits) on its training set only. Tune hyperparameters and select models
			on the validation set of that split, never on its test set. The validation set is a random draw
			(in distribution) by design; only the test set is out of distribution.
		</p>
		<pre><code
				>uv sync
uv run oodmatbench load jdft2d sgnum   # train/val/test IDs, targets, MatFold labels</code
			></pre>
		<p>
			IDs are <code>mat&lt;n&gt;</code>, row <i>n</i> of the Matbench dataset (<code>mat0</code> is
			<code>mb-jdft2d-001</code>), so structures can be taken from Matbench until the {RELEASE.zenodoDoi
				? 'Zenodo record'
				: 'Zenodo record (to follow)'} publishes them.
		</p>
	</section>

	<section class="panel">
		<h2>2. Write the predictions</h2>
		<p>
			One file per task and split, <code>
				models/&lt;name&gt;/predictions/&lt;task&gt;/&lt;split&gt;.csv.gz
			</code>, with the columns
		</p>
		<pre><code
				>mat_id,set,y_pred
mat3,val,138.02
mat171,test,59.84
…</code
			></pre>
		<p>
			<code>set</code> is <code>val</code> or <code>test</code>; training-set predictions are not
			part of the pull request. <code>y_pred</code> is a finite number in the target's units; an
			optional
			<code>y_std</code> column holds a predicted standard deviation.
		</p>
		<p>
			<b>Missing predictions.</b> Every model is scored on all canonical validation and test IDs. An ID
			without a prediction (a material the model cannot featurize) is predicted as the split's mean training
			target, for at most 5 % and at most 300 materials of each set. The metadata states which materials
			are skipped and why (e.g. single-element compositions, or structures for which no graph can be built),
			and a maintainer checks the reason; the model page shows the number of fallback predictions and
			the stated reason.
		</p>
	</section>

	<section class="panel">
		<h2>3. Describe the model</h2>
		<p>
			<code>models/&lt;name&gt;/metadata.yml</code> holds what a
			<a href={resolve('/models')}>model page</a> shows: name (the directory name), input
			(composition or structure), who added it (with optional ORCID; not necessarily the model's
			authors), description, the official model code, the training code that made the predictions
			(inside <code>models/&lt;name&gt;/</code> or on Zenodo; links to other repositories are not
			accepted), paper DOI, license, date, the training data used beyond each split's train and
			validation sets, how hyperparameters were tuned (on train and validation data only),
			representation, architecture, training settings (loss, optimizer, learning rate, epochs, batch
			size, …) and model selection, the Matbench reference entry and how the runs deviate from it,
			number of parameters, hardware, training time, and which predictions are missing and why. The
			guide has a complete example; the machine-readable schema is
			<code>schemas/metadata.schema.json</code>.
		</p>
		<p>
			<b>External data.</b> A model trained or pretrained on labels or structures from outside the training
			sets that may overlap the test materials (e.g. universal interatomic potentials trained on Materials
			Project data) is marked "external data" and ranked separately. Pretrained element embeddings without
			target labels are allowed and declared.
		</p>
		<p>
			<b>Verified.</b> A model is marked verified (✓) once a maintainer has rerun its training code
			and reproduced its predictions on at least one task and split; the maintainer records this in
			the metadata with a short note, so a submission leaves <code>verified</code> empty.
		</p>
	</section>

	<section class="panel">
		<h2>4. Check and score locally</h2>
		<pre><code
				>uv run oodmatbench validate models/&lt;name&gt;   # every problem at once
uv run oodmatbench score models/&lt;name&gt;      # the pull-request comment</code
			></pre>
		<p>
			<code>validate</code> checks the metadata, the prediction files, the coverage and the limits
			on missing predictions. <code>score</code> scores the model together with every model in the repository,
			exactly as the leaderboard will after merging: aggregates with 95 % bootstrap CIs, would-be rank,
			per-split and per-cell results and the missing IDs.
		</p>
	</section>

	<section class="panel">
		<h2>5. Open the pull request</h2>
		<p>
			The pull request changes only <code>models/&lt;name&gt;/</code>. An automated check runs the
			workflow and scoring code of the target branch on that directory alone, read as data (it fails
			if the pull request changes anything else), and posts the result as a comment, updated on
			every push. A maintainer then checks the code link, the metadata and any missing predictions,
			and merges; the results are then regenerated and the model appears on the site. Test labels
			are public (Matbench), so the benchmark relies on the honour system and the required code
			links, as Matbench does.
		</p>
	</section>
</div>

<style>
	.prose {
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 20px;
		max-width: 860px;
	}
	.prose > p {
		margin: 0;
	}
	.closed {
		padding: 14px 18px;
		border: 1px solid var(--accent);
		border-left-width: 4px;
		border-radius: 12px;
		background: var(--accent-soft);
		color: var(--ink);
	}
	h2 {
		margin: 0 0 8px;
		font-size: 18px;
		font-weight: 600;
	}
	p {
		margin: 0 0 10px;
	}
	code {
		font: 13px var(--font-mono);
		overflow-wrap: anywhere;
	}
	pre {
		margin: 0 0 10px;
		padding: 10px 12px;
		overflow-x: auto;
		border-radius: 8px;
		background: var(--surface-2);
	}
	pre code {
		overflow-wrap: normal;
	}
</style>
