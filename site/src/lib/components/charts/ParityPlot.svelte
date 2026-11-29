<script lang="ts">
	import { scaleLinear } from 'd3-scale';

	import { hexagon, PARITY_LAYOUT, type ParityView } from '$lib/detail';
	import { hexSteps } from '$lib/transforms';
	import type { ParityPanel } from '$lib/types';

	// One hexbin parity panel with ticks: `bins` [col, row, count] at `gridsize` hexagons across the
	// panel's extent, drawn at the shared `view` (only the hexagons in view). Drag pans; the wheel zooms
	// (in the grid only with Ctrl/⌘ or a trackpad pinch, so the page still scrolls); a two-finger
	// pinch zooms when `big`; a click without a drag calls `onopen`.
	let {
		panel,
		bins,
		gridsize,
		view,
		color,
		label,
		unit = '',
		big = false,
		onzoom,
		onpan,
		onopen,
		onreset,
		onstep
	}: {
		panel: ParityPanel;
		bins: [number, number, number][];
		gridsize: number;
		view: ParityView;
		color: (n: number) => string;
		label: string;
		unit?: string;
		big?: boolean;
		onzoom: (u: number, v: number, factor: number) => void;
		onpan: (du: number, dv: number) => void;
		onopen?: () => void;
		onreset?: () => void;
		/** Zoom by a factor about the task's zoom origin (the +/− keys). */
		onstep?: (factor: number) => void;
	} = $props();

	const uid = $props.id();
	const m = $derived(PARITY_LAYOUT[big ? 'big' : 'grid']);
	const S = $derived(m.S);
	const vbW = $derived(S + m.l + m.r);

	const span = $derived(panel.hi - panel.lo);
	const steps = $derived(hexSteps(panel.lo, panel.hi, gridsize));
	// hexagons at full extent, in plot units, densest drawn last; the view is a transform on
	// their group, and only those within a hexagon of the view are drawn
	const hexPath = $derived.by(() => {
		const k = S / span;
		const pts = hexagon(...steps).map(
			([dx, dy]) => `${(dx * k).toFixed(2)},${(-dy * k).toFixed(2)}`
		);
		return `M${pts.join('L')}Z`;
	});
	const all = $derived(
		[...bins]
			.sort((a, b) => a[2] - b[2])
			.map(([col, row, n]) => {
				const fx = (col * steps[0]) / 2 / span;
				const fy = (row * steps[1]) / 2 / span;
				return { key: col * 65536 + row, fx, fy, x: fx * S, y: S - fy * S, n };
			})
	);
	const hexes = $derived.by(() => {
		const r = 1 / gridsize;
		const [x0, x1, y0, y1] = [view.x - r, view.x + view.w + r, view.y - r, view.y + view.w + r];
		return all.filter((h) => h.fx >= x0 && h.fx <= x1 && h.fy >= y0 && h.fy <= y1);
	});
	const zoomT = $derived(
		`translate(${(-view.x * S) / view.w},${S - S / view.w + (view.y * S) / view.w}) scale(${1 / view.w})`
	);

	const px = (u: number) => ((u - view.x) / view.w) * S;
	const py = (v: number) => S - ((v - view.y) / view.w) * S;
	const ticks = (from: number) => {
		const s = scaleLinear().domain([panel.lo + from * span, panel.lo + (from + view.w) * span]);
		const n = big ? 6 : 4;
		const fmt = s.tickFormat(n);
		// thousands as 1.5k, so grid labels stay short
		const label = (t: number) => (Math.abs(t) >= 1000 ? `${+(t / 1000).toFixed(2)}k` : fmt(t));
		return s.ticks(n).map((t) => ({ f: (t - panel.lo) / span, label: label(t) }));
	};
	const xTicks = $derived(ticks(view.x));
	const yTicks = $derived(ticks(view.y));

	// --- interaction -----------------------------------------------------------------------------
	let svg: SVGSVGElement | undefined = $state();
	const pointers = new Map<number, { x: number; y: number }>();
	let moved = 0;

	/** Client pixels per plot unit. */
	const scale = () => (svg ? svg.getBoundingClientRect().width / vbW : 1);
	/** Fraction point (u, v) of the extent under a client position, clamped to the plot. */
	function at(clientX: number, clientY: number): [number, number] {
		const r = svg!.getBoundingClientRect();
		const k = scale();
		const sx = Math.min(Math.max((clientX - r.left) / k - m.l, 0), S);
		const sy = Math.min(Math.max((clientY - r.top) / k - m.t, 0), S);
		return [view.x + (sx / S) * view.w, view.y + ((S - sy) / S) * view.w];
	}

	function down(e: PointerEvent) {
		if (e.button !== 0) return;
		// grid on touch: leave the gesture to page scrolling; a tap still opens
		pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
		if (pointers.size === 1) moved = 0;
		if (big || e.pointerType !== 'touch') svg?.setPointerCapture(e.pointerId);
	}
	function move(e: PointerEvent) {
		const p = pointers.get(e.pointerId);
		if (!p || (!big && e.pointerType === 'touch')) return;
		const k = scale() * S;
		if (pointers.size === 2 && big) {
			const o = [...pointers.values()].find((q) => q !== p)!;
			const d0 = Math.hypot(p.x - o.x, p.y - o.y);
			const d1 = Math.hypot(e.clientX - o.x, e.clientY - o.y);
			const [u, v] = at((e.clientX + o.x) / 2, (e.clientY + o.y) / 2);
			if (d0 > 0 && d1 > 0) onzoom(u, v, d0 / d1);
			moved += Math.abs(d1 - d0);
		} else if (pointers.size === 1) {
			const dx = e.clientX - p.x;
			const dy = e.clientY - p.y;
			moved += Math.abs(dx) + Math.abs(dy);
			if (moved > 3) onpan((-dx / k) * view.w, (dy / k) * view.w);
		}
		p.x = e.clientX;
		p.y = e.clientY;
	}
	function up(e: PointerEvent) {
		if (!pointers.delete(e.pointerId)) return;
		if (e.type === 'pointerup' && pointers.size === 0 && moved <= 3) onopen?.();
	}

	$effect(() => {
		// non-passive, so the page does not scroll while the plot zooms
		const el = svg;
		if (!el) return;
		const wheel = (e: WheelEvent) => {
			if (!big && !e.ctrlKey && !e.metaKey) return;
			e.preventDefault();
			const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
			const [u, v] = at(e.clientX, e.clientY);
			// a wheel notch (~100) and a pinch step (~1–10) both zoom by at most ~20 %
			onzoom(u, v, Math.exp(Math.min(Math.max(dy, -20), 20) * 0.01));
		};
		el.addEventListener('wheel', wheel, { passive: false });
		return () => el.removeEventListener('wheel', wheel);
	});

	function key(e: KeyboardEvent) {
		const step = 0.1 * view.w;
		const act: Record<string, () => void> = {
			Enter: () => onopen?.(),
			' ': () => onopen?.(),
			'+': () => onstep?.(1 / 1.5),
			'=': () => onstep?.(1 / 1.5),
			'-': () => onstep?.(1.5),
			'0': () => onreset?.(),
			...(big && {
				ArrowLeft: () => onpan(-step, 0),
				ArrowRight: () => onpan(step, 0),
				ArrowUp: () => onpan(0, step),
				ArrowDown: () => onpan(0, -step)
			})
		};
		const f = act[e.key];
		if (f) {
			e.preventDefault();
			e.stopPropagation();
			f();
		}
	}
</script>

<svg
	bind:this={svg}
	class:big
	class:zoomed={view.w < 1}
	viewBox="{-m.l} {-m.t} {vbW} {S + m.t + m.b}"
	role="button"
	aria-roledescription="zoomable plot"
	tabindex="0"
	aria-label={label}
	onpointerdown={down}
	onpointermove={move}
	onpointerup={up}
	onpointercancel={up}
	ondblclick={() => big && onreset?.()}
	onkeydown={key}
>
	<defs>
		<clipPath id="clip-{uid}"><rect width={S} height={S} /></clipPath>
	</defs>
	<rect class="bg" width={S} height={S} rx="2" />
	<g clip-path="url(#clip-{uid})">
		<g transform={zoomT}>
			{#each hexes as h (h.key)}
				<path d={hexPath} transform="translate({h.x},{h.y})" fill={color(h.n)} />
			{/each}
		</g>
		<line class="ref" x1={px(-1)} y1={py(-1)} x2={px(2)} y2={py(2)} />
	</g>
	<g class="axis">
		{#each xTicks as t (t.label)}
			<line x1={px(t.f)} x2={px(t.f)} y1={S} y2={S + 3} />
			<text x={px(t.f)} y={S + (big ? 15 : 14)} text-anchor="middle">{t.label}</text>
		{/each}
		{#each yTicks as t (t.label)}
			<line x1="-3" x2="0" y1={py(t.f)} y2={py(t.f)} />
			<text x="-5" y={py(t.f)} dy="0.32em" text-anchor="end">{t.label}</text>
		{/each}
		{#if big}
			<text class="title" x={S / 2} y={S + 34} text-anchor="middle">true [{unit}]</text>
			<text
				class="title"
				transform="translate({-m.l + 12},{S / 2}) rotate(-90)"
				text-anchor="middle"
			>
				predicted [{unit}]
			</text>
		{/if}
	</g>
</svg>

<style>
	svg {
		display: block;
		width: 100%;
		height: auto;
		cursor: zoom-in;
		user-select: none;
		-webkit-user-select: none;
	}
	svg.zoomed,
	svg.big {
		cursor: grab;
	}
	svg.big {
		touch-action: none;
	}
	svg:active.zoomed,
	svg:active.big {
		cursor: grabbing;
	}
	svg:focus:not(:focus-visible) {
		outline: none;
	}
	svg:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.bg {
		fill: var(--surface-2);
	}
	.ref {
		stroke: var(--muted);
		stroke-dasharray: 4 3;
		stroke-width: 1;
		pointer-events: none;
	}
	.axis line {
		stroke: var(--muted);
	}
	.axis text {
		fill: var(--muted);
		font: 12px var(--font-mono);
	}
	.big .axis .title {
		fill: var(--ink-2);
		font: 13px var(--font-text);
	}
</style>
