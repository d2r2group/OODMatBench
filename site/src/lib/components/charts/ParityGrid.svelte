<script lang="ts">
	import { scaleSequentialLog } from 'd3-scale';
	import { interpolateViridis } from 'd3-scale-chromatic';

	import {
		binGridsize,
		FULL_VIEW,
		panView,
		plotPixels,
		zoomCorner,
		zoomOrigin,
		zoomView,
		type ParityItem,
		type ParityView
	} from '$lib/detail';
	import { sig } from '$lib/charts';
	import { loadPoints, rebin } from '$lib/parityPoints';
	import type { ParityPanel } from '$lib/types';
	import ParityPlot from './ParityPlot.svelte';

	// Hexbin parity plots (Fig. S7, cf. MatFold Fig. 2a): true vs predicted test values, one square
	// panel per item on the task's padded target range, colour = materials per bin on a log scale
	// shared by the panels (viridis), y = x dashed; predictions outside the range are counted.
	// Zoom and pan are one view shared by every panel and the enlarged one (click a panel). The
	// panels are binned in the browser from their raw points (fetched when the grid loads), with a
	// gridsize per view for ~10 px hexagons at its rendered width and zoom (`binGridsize`); until
	// every panel's points are in, they show the exported Fig. S7 bins.
	let { items, unit }: { items: ParityItem[]; unit: string } = $props();

	let view = $state<ParityView>(FULL_VIEW);
	let open = $state<number | null>(null);
	let cellW = $state(0);
	let bigW = $state(0);
	const gridG = $derived(cellW > 0 ? binGridsize(plotPixels(cellW), view.w) : undefined);
	const bigG = $derived(bigW > 0 ? binGridsize(plotPixels(bigW, true), view.w) : undefined);

	const srcKey = (it: ParityItem) =>
		it.source ? `${it.source.dataset}/${it.source.model}/${it.source.split}` : '';
	let points = $state.raw<Record<string, { t: Float32Array; p: Float32Array }>>({});
	let pointsFailed = $state(false);
	$effect(() => {
		for (const it of items) {
			const s = it.source;
			const k = srcKey(it);
			if (!s || !it.panel || k in points) continue;
			loadPoints(s.dataset, s.model, s.split)
				.then((v) => (points = { ...points, [k]: v }))
				.catch((e) => {
					console.warn('parity points:', e);
					pointsFailed = true;
				});
		}
	});
	const ready = $derived(items.every((it) => !it.panel || !it.source || srcKey(it) in points));
	const loading = $derived(!ready && !pointsFailed);
	/** A panel's bins at gridsize `g` and that gridsize; the exported ones until points are in. */
	function binsOf(it: ParityItem, p: ParityPanel, g: number | undefined) {
		if (g === undefined || !ready || !it.source) return { bins: p.bins, gridsize: p.gridsize };
		return { bins: rebin(srcKey(it), points[srcKey(it)]!, p, g), gridsize: g };
	}
	/** Colour scale shared by every panel binned at `g`, and its top count. */
	function colorsAt(g: number | undefined) {
		const all = items.flatMap((it) => (it.panel ? [binsOf(it, it.panel, g)] : []));
		const vmax = Math.max(2, ...all.flatMap((b) => b.bins.map((x) => x[2])));
		return {
			vmax,
			gridsize: all[0]?.gridsize,
			color: scaleSequentialLog(interpolateViridis).domain([1, vmax])
		};
	}
	const gridScale = $derived(colorsAt(gridG));
	const bigScale = $derived(open == null ? undefined : colorsAt(bigG));
	const bar = `linear-gradient(90deg, ${[0, 0.25, 0.5, 0.75, 1].map((t) => interpolateViridis(t)).join(', ')})`;

	const zoom = (u: number, v: number, f: number) => (view = zoomView(view, u, v, f));
	const pan = (du: number, dv: number) => (view = panView(view, du, dv));
	const reset = () => (view = FULL_VIEW);
	// the zoom buttons and keys keep the task's smallest target, truncated toward zero, in the
	// lower-left corner (`zoomOrigin`)
	const origin = $derived.by(() => {
		const p = items.find((i) => i.panel)?.panel;
		return p ? zoomOrigin(p.lo, p.hi, p.pad) : 0;
	});
	const zoomStep = (f: number) => (view = zoomCorner(view, origin, f));
	// a new task (another extent) starts unzoomed
	const extents = $derived(
		[...new Set(items.flatMap((i) => (i.panel ? [`${i.panel.lo}:${i.panel.hi}`] : [])))].join()
	);
	$effect(() => {
		void extents;
		view = FULL_VIEW;
		pointsFailed = false;
	});

	const openable = $derived(items.flatMap((it, k) => (it.panel ? [k] : [])));
	const current = $derived(open == null ? undefined : items[open]);
	let dialog: HTMLDialogElement | undefined = $state();
	$effect(() => {
		if (!dialog) return;
		if (current?.panel && !dialog.open) dialog.showModal();
		else if (!current?.panel && dialog.open) dialog.close();
	});
	const step = (d: number) => {
		const i = openable.indexOf(open ?? -1);
		open = openable[(i + d + openable.length) % openable.length] ?? null;
	};
	const label = (it: ParityItem) =>
		`Parity plot, ${it.title}: ${it.panel?.n_test} test materials, MAE ${sig(it.mae, 3)}`;
</script>

<div class="grid">
	{#each items as it, k (it.key)}
		<figure bind:clientWidth={cellW}>
			<figcaption>
				<span class="t">{it.title}{it.duplicate ? ' †' : ''}</span>
				<span class="mono">MAE {sig(it.mae, 3)}</span>
			</figcaption>
			{#if it.panel}
				{@const b = binsOf(it, it.panel, gridG)}
				<ParityPlot
					panel={it.panel}
					bins={b.bins}
					gridsize={b.gridsize}
					{view}
					color={gridScale.color}
					label="{label(it)}. Click to enlarge."
					onzoom={zoom}
					onpan={pan}
					onreset={reset}
					onstep={zoomStep}
					onopen={() => (open = k)}
				/>
				<div class="foot">
					n = {it.panel.n_test}{it.panel.n_outside ? ` · ${it.panel.n_outside} outside` : ''}
				</div>
			{:else}
				<div class="none">no predictions</div>
			{/if}
		</figure>
	{/each}
</div>
<div class="legend-row">
	<span>true (x) vs predicted (y) [{unit}], same range in every panel</span>
	<span class="bar" style:background={bar}></span>
	<span class="mono">1 … {gridScale.vmax} per bin (log), {gridScale.gridsize} bins across</span>
</div>
<div class="zoom-row">
	<div class="zoom-btns" role="group" aria-label="Zoom all parity plots">
		<button
			type="button"
			onclick={() => zoomStep(1.5)}
			disabled={view.w >= 1}
			aria-label="Zoom out"
		>
			−
		</button>
		<button type="button" onclick={() => zoomStep(1 / 1.5)} aria-label="Zoom in">+</button>
		<button type="button" onclick={reset} disabled={view.w >= 1}>Reset</button>
	</div>
	<span>
		Click a panel to enlarge · Ctrl/⌘ + scroll or pinch to zoom · drag to pan · all panels move
		together
	</span>
	{#if loading}<span class="status" role="status">loading points…</span>{/if}
	{#if pointsFailed}<span class="status" role="status">
			raw points unavailable: showing the exported bins
		</span>{/if}
</div>

<dialog
	bind:this={dialog}
	onclose={() => (open = null)}
	onclick={(e) => {
		// the backdrop only: a click on the dialog's own padding also targets it
		if (e.target !== dialog || !dialog) return;
		const r = dialog.getBoundingClientRect();
		const inside =
			e.clientX >= r.left && e.clientX <= r.right && e.clientY >= r.top && e.clientY <= r.bottom;
		if (!inside) dialog.close();
	}}
	onkeydown={(e) => {
		if (e.key === 'PageDown' || (e.key === 'ArrowRight' && e.shiftKey)) step(1);
		else if (e.key === 'PageUp' || (e.key === 'ArrowLeft' && e.shiftKey)) step(-1);
		else return;
		e.preventDefault();
	}}
>
	{#if current?.panel}
		{@const p = current.panel}
		{@const b = binsOf(current, p, bigG)}
		<header>
			<div>
				<h3>{current.title}{current.duplicate ? ' †' : ''}</h3>
				<span class="mono">MAE {sig(current.mae, 3)} {unit}</span>
				<span class="n">n = {p.n_test}{p.n_outside ? ` · ${p.n_outside} outside` : ''}</span>
			</div>
			<div class="nav">
				{#if openable.length > 1}
					<button type="button" onclick={() => step(-1)} aria-label="Previous panel">‹</button>
					<button type="button" onclick={() => step(1)} aria-label="Next panel">›</button>
				{/if}
				<button type="button" onclick={() => dialog?.close()} aria-label="Close">✕</button>
			</div>
		</header>
		<div bind:clientWidth={bigW}>
			<ParityPlot
				panel={p}
				bins={b.bins}
				gridsize={b.gridsize}
				{view}
				color={bigScale!.color}
				{unit}
				big
				label="{label(current)}. Plus and minus zoom, arrow keys pan, 0 resets."
				onzoom={zoom}
				onpan={pan}
				onreset={reset}
				onstep={zoomStep}
			/>
		</div>
		<div class="legend-row">
			<span class="bar" style:background={bar}></span>
			<span class="mono">1 … {bigScale!.vmax} per bin (log), {bigScale!.gridsize} bins across</span>
		</div>
		<footer>
			<div class="zoom-btns" role="group" aria-label="Zoom">
				<button
					type="button"
					onclick={() => zoomStep(1.5)}
					disabled={view.w >= 1}
					aria-label="Zoom out"
				>
					−
				</button>
				<button type="button" onclick={() => zoomStep(1 / 1.5)} aria-label="Zoom in">+</button>
				<button type="button" onclick={reset} disabled={view.w >= 1}>Reset</button>
			</div>
			<span>
				Scroll or pinch to zoom · drag to pan · double-click to reset · ‹ › or PgUp/PgDn for other
				panels
			</span>
		</footer>
	{/if}
</dialog>

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
		gap: 12px;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		display: flex;
		justify-content: space-between;
		gap: 6px;
		margin-bottom: 4px;
		font-size: 13px;
	}
	figcaption .t {
		font-weight: 500;
	}
	figcaption .mono {
		color: var(--ink-2);
		font-size: 12px;
	}
	.foot,
	.none {
		color: var(--muted);
		font-size: 12px;
	}
	.none {
		display: grid;
		place-items: center;
		aspect-ratio: 1;
		border: 1px dashed var(--line);
		border-radius: 4px;
	}
	.legend-row {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px 12px;
		margin-top: 10px;
		color: var(--muted);
		font-size: 13px;
	}
	.bar {
		width: 120px;
		height: 10px;
		border-radius: 2px;
	}
	.zoom-row,
	footer {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px 12px;
		margin-top: 8px;
		color: var(--muted);
		font-size: 12px;
	}
	.status {
		color: var(--accent);
	}
	.zoom-btns,
	.nav {
		display: inline-flex;
		overflow: hidden;
		border: 1px solid var(--line);
		border-radius: 8px;
	}
	button {
		min-width: 30px;
		padding: 5px 10px;
		border: 0;
		background: transparent;
		color: var(--ink-2);
		font: 500 13px/1 var(--font-text);
		cursor: pointer;
	}
	button + button {
		border-left: 1px solid var(--line);
	}
	button:hover:not(:disabled) {
		background: var(--accent-soft);
		color: var(--accent);
	}
	button:disabled {
		color: var(--muted);
		opacity: 0.5;
		cursor: not-allowed;
	}
	dialog {
		width: min(640px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
		padding: 16px;
		border: 1px solid var(--line);
		border-radius: 12px;
		background: var(--surface);
		color: var(--ink);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.55);
	}
	header {
		display: flex;
		justify-content: space-between;
		align-items: flex-start;
		gap: 12px;
		margin-bottom: 8px;
	}
	header > div:first-child {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 4px 12px;
	}
	h3 {
		margin: 0;
		font: 600 17px var(--font-display);
	}
	header .mono {
		color: var(--ink-2);
		font-size: 13px;
	}
	header .n {
		color: var(--muted);
		font-size: 13px;
	}
	.nav {
		flex: none;
	}
</style>
