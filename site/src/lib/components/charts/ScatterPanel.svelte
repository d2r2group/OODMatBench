<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear, scaleLog } from 'd3-scale';

	import { markerPath } from '$lib/charts';
	import type { ScatterPoint } from '$lib/detail';
	import { fmt, ratioTicks } from '$lib/transforms';
	import type { Meta } from '$lib/types';
	import ChartPanel from '../ChartPanel.svelte';
	import Tooltip from '../Tooltip.svelte';

	// A scatter in a panel (Figs S1 a, S2 a, S5, S6 a): log or linear axes, the y = x diagonal
	// (`diagonal`, square log-log) or the ×1 reference line (`ratioY`, the figures' ratio ticks).
	let {
		id,
		title,
		sub,
		points,
		meta,
		xLabel,
		yLabel,
		xLog = false,
		yLog = false,
		diagonal = false,
		ratioY = false,
		columns,
		takeaway,
		notes = [],
		controls,
		legend
	}: {
		id?: string;
		title: string;
		sub: string;
		points: ScatterPoint[];
		meta: Meta;
		xLabel: string;
		yLabel: string;
		xLog?: boolean;
		yLog?: boolean;
		diagonal?: boolean;
		ratioY?: boolean;
		columns: string[];
		takeaway?: string;
		notes?: string[];
		controls?: Snippet;
		legend?: Snippet;
	} = $props();

	let width = $state(560);
	let tip = $state<{ x: number; y: number; p: ScatterPoint } | null>(null);

	const W = $derived(Math.max(280, width));
	const m = { l: 56, r: 12, t: 12, b: 44 };
	const H = $derived(diagonal ? Math.min(W - m.l - m.r, 420) + m.t + m.b : W < 560 ? 300 : 340);
	const finite = (vs: (number | undefined)[], log: boolean) =>
		vs.filter((v): v is number => v != null && Number.isFinite(v) && (!log || v > 0));
	const xs = $derived(
		finite(
			points.flatMap((p) => [p.x, p.xlo, p.xhi]),
			xLog || diagonal
		)
	);
	const ys = $derived(
		finite(
			points.flatMap((p) => [p.y, p.ylo, p.yhi]),
			yLog || diagonal
		)
	);
	const domain = (vs: number[], log: boolean, withOne: boolean): [number, number] => {
		let lo = Math.min(...vs);
		let hi = Math.max(...vs);
		if (withOne) [lo, hi] = [Math.min(lo, 1), Math.max(hi, 1)];
		if (log) return [lo / 1.25, hi * 1.25];
		const pad = (hi - lo) * 0.06 || 0.1;
		return [lo - pad, hi + pad];
	};
	const both = $derived(domain([...xs, ...ys], true, false));
	const x = $derived.by(() => {
		const d = diagonal ? both : domain(xs, xLog, false);
		const s = xLog ? scaleLog().domain(d) : scaleLinear().domain(d).nice();
		return s.range([m.l, diagonal ? m.l + (H - m.t - m.b) : W - m.r]);
	});
	const y = $derived.by(() => {
		const d = diagonal ? both : domain(ys, yLog, ratioY);
		const s = yLog ? scaleLog().domain(d) : scaleLinear().domain(d).nice();
		return s.range([H - m.b, m.t]);
	});
	const logTicks = (lo: number, hi: number) => {
		const out: number[] = [];
		for (let k = Math.floor(Math.log10(lo)); k <= Math.ceil(Math.log10(hi)); k++)
			for (const f of [1, 2, 5]) {
				const t = f * 10 ** k;
				if (t >= lo && t <= hi) out.push(Number(t.toPrecision(3)));
			}
		// at most ~6 labels: decades only when 1-2-5 would crowd the axis
		return out.length > 7 ? out.filter((t) => /^10*$|^0\.0*1$/.test(String(t))) : out;
	};
	const xTicks = $derived.by(() => {
		const [lo = 1, hi = 1] = x.domain();
		return xLog ? logTicks(lo, hi) : x.ticks(W < 560 ? 4 : 6);
	});
	const yTicks = $derived.by(() => {
		const [lo = 1, hi = 1] = y.domain();
		if (yLog && ratioY) return ratioTicks(meta.ratio_ticks, lo * 1.25, hi / 1.25);
		return yLog ? logTicks(lo, hi) : y.ticks(5);
	});
	const tickText = (t: number, ratio: boolean) => (ratio ? `×${t}` : `${Number(t.toPrecision(3))}`);
	const scale = $derived(width / W);
	const show = (p: ScatterPoint) => (tip = { x: x(p.x) * scale, y: y(p.y) * scale + 10, p });
	const [xMin = 0, xMax = 1] = $derived(x.domain());
</script>

<ChartPanel {id} {title} {sub} {takeaway} {notes} {controls}>
	{#snippet chart()}
		<div class="chart" bind:clientWidth={width}>
			<svg viewBox="0 0 {W} {H}" role="img" aria-label="{yLabel} against {xLabel}">
				<g class="grid">
					{#each yTicks as t (t)}
						<line x1={m.l} x2={x(xMax)} y1={y(t)} y2={y(t)} />
						<text x={m.l - 8} y={y(t) + 4} text-anchor="end">{tickText(t, ratioY)}</text>
					{/each}
					{#each xTicks as t (t)}
						<line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} />
						<text x={x(t)} y={H - m.b + 16} text-anchor="middle">{tickText(t, false)}</text>
					{/each}
				</g>
				{#if diagonal}
					<line class="ref" x1={x(xMin)} x2={x(xMax)} y1={y(xMin)} y2={y(xMax)} />
				{/if}
				{#if ratioY}
					<line class="ref" x1={m.l} x2={x(xMax)} y1={y(1)} y2={y(1)} />
				{/if}
				<text x={(m.l + x(xMax)) / 2} y={H - 6} text-anchor="middle">{xLabel}</text>
				<text
					x="14"
					y={(m.t + H - m.b) / 2}
					text-anchor="middle"
					transform="rotate(-90 14 {(m.t + H - m.b) / 2})"
				>
					{yLabel}
				</text>
				{#each points as p (p.key)}
					<g
						class="mark"
						class:dim={p.dim}
						role="button"
						tabindex="0"
						aria-label="{p.head}: {p.lines.join(', ')}"
						onpointerenter={() => show(p)}
						onpointerleave={() => (tip = null)}
						onfocus={() => show(p)}
						onblur={() => (tip = null)}
					>
						{#if p.xlo != null && p.xhi != null}
							<line
								x1={x(p.xlo)}
								x2={x(p.xhi)}
								y1={y(p.y)}
								y2={y(p.y)}
								stroke={p.color}
								stroke-width="1"
								opacity="0.7"
							/>
						{/if}
						{#if p.ylo != null && p.yhi != null}
							<line
								x1={x(p.x)}
								x2={x(p.x)}
								y1={y(p.ylo)}
								y2={y(p.yhi)}
								stroke={p.color}
								stroke-width="1"
								opacity="0.7"
							/>
						{/if}
						<path
							d={markerPath(p.marker ?? 'o', 4.5)}
							transform="translate({x(p.x)},{y(p.y)})"
							fill={p.open ? 'none' : p.color}
							stroke={p.open ? p.color : 'var(--ring)'}
							stroke-width={p.open ? 1.4 : 0.8}
						/>
					</g>
				{/each}
			</svg>
			{#if tip}
				<Tooltip x={tip.x} y={tip.y} {width}>
					<div class="h">{tip.p.head}</div>
					{#each tip.p.lines as l (l)}<div>{l}</div>{/each}
				</Tooltip>
			{/if}
		</div>
		{@render legend?.()}
	{/snippet}
	{#snippet table()}
		<table class="data">
			<thead>
				<tr>
					{#each columns as c, i (c)}<th class:num={i > 1}>{c}</th>{/each}
				</tr>
			</thead>
			<tbody>
				{#each points as p (p.key)}
					<tr>
						{#each p.row as v, i (i)}<td class:num={i > 1}>{v}</td>{/each}
					</tr>
				{/each}
			</tbody>
		</table>
	{/snippet}
</ChartPanel>

<style>
	.mark {
		transition: opacity 0.15s;
	}
	.mark.dim {
		opacity: 0.12;
	}
</style>
