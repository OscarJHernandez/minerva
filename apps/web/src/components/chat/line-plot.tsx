/** A small dependency-free SVG line chart: several series, axes with round ticks, a legend. */

import {
  useId,
  useImperativeHandle,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
  type Ref,
} from "react";
import { ZoomControls } from "@/components/plot-controls";
import { formatValue } from "@/lib/plot-export";
import { nearestByX, orderedDomain, panDomain, scaleDomain, stops } from "@/lib/plot-viewport";

export interface PlotSeries {
  label: string;
  x: number[];
  y: number[];
  /**
   * Optional: separate runs of points, each drawn as its own path, so a gap (a pole, a point where the
   * curve is undefined) is never drawn across. When given, the runs are drawn and extents are read from
   * them instead of `x` and `y`, which stay as the series' own data (use `[]`).
   */
  segments?: ReadonlyArray<ReadonlyArray<readonly [number, number]>>;
  /** The samples hover reads values from (a mass function's points, or the curve's samples). */
  hover?: ReadonlyArray<readonly [number, number]>;
}

const W = 520;
const H = 300;
const M = { l: 58, r: 12, t: 12, b: 44 };
const DASHES = ["", "7 3", "2 3", "9 3 2 3", "1 4", "11 4"];

export function seriesColor(i: number): string {
  return `var(--series-${(i % 6) + 1})`;
}

/** Round tick positions (1, 2 or 5 times a power of ten) covering [min, max]. */
export function niceTicks(min: number, max: number, target = 5): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / target;
  const power = Math.pow(10, Math.floor(Math.log10(raw)));
  const fraction = raw / power;
  const step = (fraction < 1.5 ? 1 : fraction < 3 ? 2 : fraction < 7 ? 5 : 10) * power;
  const first = Math.ceil(min / step - 1e-9);
  const ticks: number[] = [];
  for (let k = first; k * step <= max + step * 1e-9; k++) {
    ticks.push(Number((k * step).toPrecision(12)));
  }
  return ticks;
}

export function formatTick(v: number): string {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(1).replace("e+", "e");
  return String(Number(v.toPrecision(4)));
}

/** Where the plot area is, for an overlay drawn in the chart's own coordinates. */
export interface PlotGeometry {
  px: (x: number) => number;
  py: (y: number) => number;
  left: number;
  right: number;
  top: number;
  bottom: number;
  xDomain: [number, number];
  yDomain: [number, number];
}

export function extent(values: number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (lo === Infinity) return [0, 1];
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.1 || 1;
    return [lo - pad, hi + pad];
  }
  const pad = (hi - lo) * 0.04;
  return [lo - pad, hi + pad];
}

export function LinePlot({
  series,
  xLabel,
  yLabel,
  label,
  yFloor,
  xDomain,
  yDomain,
  overlay,
  svgRef,
  interactive = false,
}: {
  series: PlotSeries[];
  xLabel: string;
  yLabel: string;
  /** Accessible name of the chart. */
  label: string;
  /** Start the y axis here (for quantities that cannot be negative, such as a drift). */
  yFloor?: number;
  /** Fix the x axis (for example the window the user asked for) instead of reading it from the data. */
  xDomain?: [number, number];
  /**
   * Fix the y axis. Series are then clipped to the plot area, so a curve that leaves the view runs off the
   * edge instead of over the axes.
   */
  yDomain?: [number, number];
  /** Extra marks (bars, markers) drawn over the series in the chart's coordinates. */
  overlay?: (g: PlotGeometry) => ReactNode;
  /** The chart's `<svg>`, for exporting it. */
  svgRef?: Ref<SVGSVGElement>;
  /** Zoom, reset and hover values (needs `hover` samples on the series). */
  interactive?: boolean;
}) {
  const clipId = useId();
  const innerRef = useRef<SVGSVGElement | null>(null);
  useImperativeHandle(svgRef, () => innerRef.current as SVGSVGElement);
  const [zoom, setZoom] = useState<{ x: [number, number]; y: [number, number] } | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const [drag, setDrag] = useState<{ a: [number, number]; b: [number, number] } | null>(null);
  const [bx0, bx1] =
    xDomain ??
    extent(
      series.flatMap((s) => (s.segments ? s.segments.flatMap((g) => g.map((p) => p[0])) : s.x)),
    );
  const [lo, hi] = extent(
    series.flatMap((s) => (s.segments ? s.segments.flatMap((g) => g.map((p) => p[1])) : s.y)),
  );
  const by0 = yDomain ? yDomain[0] : (yFloor ?? lo);
  const by1 = yDomain ? yDomain[1] : yFloor === undefined ? hi : hi > yFloor ? hi : yFloor + 1;
  const [x0, x1] = zoom ? zoom.x : [bx0, bx1];
  const [y0, y1] = zoom ? zoom.y : [by0, by1];
  const clipped = Boolean(yDomain) || zoom !== null;
  const samples = series.map((s) => s.hover ?? []);
  const keyStops = stops(samples);
  const readout =
    cursor === null
      ? null
      : series.map((s, i) => {
          const p = nearestByX(samples[i] ?? [], cursor);
          const span = x1 - x0;
          const near = p !== null && Math.abs(p[0] - cursor) <= span * 0.02;
          return { label: s.label, x: p?.[0], y: p?.[1], near, i };
        });
  const baseX: [number, number] = [bx0, bx1];
  const baseY: [number, number] = [by0, by1];
  const view = () => ({ x: [x0, x1] as [number, number], y: [y0, y1] as [number, number] });
  const zoomBy = (f: number) => {
    const v = view();
    setZoom({ x: scaleDomain(v.x, f), y: scaleDomain(v.y, f) });
  };
  const toData = (e: PointerEvent<SVGSVGElement>): [number, number] | null => {
    const el = innerRef.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return null;
    const sx = ((e.clientX - r.left) / r.width) * W;
    const sy = ((e.clientY - r.top) / r.height) * H;
    const cx = Math.min(Math.max(sx, M.l), W - M.r);
    const cy = Math.min(Math.max(sy, M.t), H - M.b);
    return [
      x0 + ((cx - M.l) / (W - M.l - M.r)) * (x1 - x0),
      y0 + ((H - M.b - cy) / (H - M.t - M.b)) * (y1 - y0),
    ];
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!interactive) return;
    const k = e.key;
    if (k === "+" || k === "=") zoomBy(0.5);
    else if (k === "-" || k === "_") zoomBy(2);
    else if (k === "0" || k === "Escape") {
      setZoom(null);
      setCursor(null);
    } else if ((k === "ArrowLeft" || k === "ArrowRight") && keyStops.length > 0) {
      const dir = k === "ArrowRight" ? 1 : -1;
      const at = cursor ?? (dir > 0 ? x0 - 1e-300 : x1 + 1e-300);
      const visible = keyStops.filter((v) => v >= x0 && v <= x1);
      const next =
        dir > 0 ? visible.find((v) => v > at) : [...visible].reverse().find((v) => v < at);
      setCursor(next ?? (dir > 0 ? visible[visible.length - 1] : visible[0]) ?? null);
    } else if (k === "ArrowUp" || k === "ArrowDown") {
      if (!zoom) return;
      setZoom({ x: zoom.x, y: panDomain(zoom.y, k === "ArrowUp" ? 0.2 : -0.2) });
    } else return;
    e.preventDefault();
  };
  const px = (x: number) => M.l + ((x - x0) / (x1 - x0)) * (W - M.l - M.r);
  const py = (y: number) => H - M.b - ((y - y0) / (y1 - y0)) * (H - M.t - M.b);
  const xt = niceTicks(x0, x1);
  const cursorX = cursor !== null && cursor >= x0 && cursor <= x1 ? cursor : null;
  const yt = niceTicks(y0, y1);

  return (
    <figure className="mt-2">
      <div className="max-w-[640px] overflow-x-auto rounded has-[svg:focus-visible]:outline-2 has-[svg:focus-visible]:-outline-offset-2 has-[svg:focus-visible]:outline-accent">
        <svg
          ref={innerRef}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={label}
          className="w-full text-muted outline-none"
          style={{ minWidth: 380, maxWidth: 640 }}
          tabIndex={interactive ? 0 : undefined}
          onKeyDown={onKey}
          onPointerMove={
            interactive
              ? (e) => {
                  const d = toData(e);
                  if (!d) return;
                  if (drag) setDrag({ a: drag.a, b: d });
                  else setCursor(d[0]);
                }
              : undefined
          }
          onPointerDown={
            interactive
              ? (e) => {
                  const d = toData(e);
                  if (!d) return;
                  setCursor(d[0]);
                  if (e.pointerType === "mouse") {
                    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                    setDrag({ a: d, b: d });
                  }
                }
              : undefined
          }
          onPointerUp={
            interactive
              ? () => {
                  if (drag) {
                    const bx = orderedDomain(drag.a[0], drag.b[0], (x1 - x0) * 0.02);
                    const by = orderedDomain(drag.a[1], drag.b[1], (y1 - y0) * 0.02);
                    if (bx && by) setZoom({ x: bx, y: by });
                    setDrag(null);
                  }
                }
              : undefined
          }
          onPointerLeave={interactive ? () => setDrag(null) : undefined}
          data-testid={interactive ? "plot-svg" : undefined}
        >
          <title>{label}</title>
          {clipped && (
            <clipPath id={clipId}>
              <rect x={M.l} y={M.t} width={W - M.l - M.r} height={H - M.t - M.b} />
            </clipPath>
          )}
          {yt.map((v) => (
            <g key={`y${v}`}>
              <line x1={M.l} x2={W - M.r} y1={py(v)} y2={py(v)} stroke="var(--rule)" />
              <text x={M.l - 6} y={py(v) + 4.5} textAnchor="end" fontSize="13" fill="currentColor">
                {formatTick(v)}
              </text>
            </g>
          ))}
          {xt.map((v) => (
            <g key={`x${v}`}>
              <line x1={px(v)} x2={px(v)} y1={H - M.b} y2={H - M.b + 4} stroke="currentColor" />
              <text
                x={px(v)}
                y={H - M.b + 18}
                textAnchor="middle"
                fontSize="13"
                fill="currentColor"
              >
                {formatTick(v)}
              </text>
            </g>
          ))}
          <line x1={M.l} x2={W - M.r} y1={H - M.b} y2={H - M.b} stroke="currentColor" />
          <line x1={M.l} x2={M.l} y1={M.t} y2={H - M.b} stroke="currentColor" />
          <text
            x={(M.l + W - M.r) / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="13"
            fill="currentColor"
          >
            {xLabel}
          </text>
          <text
            x={12}
            y={(M.t + H - M.b) / 2}
            textAnchor="middle"
            fontSize="13"
            fill="currentColor"
            transform={`rotate(-90 12 ${(M.t + H - M.b) / 2})`}
          >
            {yLabel}
          </text>
          <g clipPath={clipped ? `url(#${clipId})` : undefined}>
            {series.map((s, i) => {
              if (s.segments) {
                // Each run is its own path; a non-finite value splits a run instead of being joined across,
                // and a piece of a single sample is drawn as a dot (a path of one point draws nothing).
                const pieces: Array<Array<readonly [number, number]>> = [];
                for (const run of s.segments) {
                  let current: Array<readonly [number, number]> = [];
                  for (const p of run) {
                    if (Number.isFinite(p[0]) && Number.isFinite(p[1])) current.push(p);
                    else if (current.length > 0) {
                      pieces.push(current);
                      current = [];
                    }
                  }
                  if (current.length > 0) pieces.push(current);
                }
                return pieces.map((piece, r) => {
                  const only = piece.length === 1 ? piece[0] : undefined;
                  if (only !== undefined) {
                    return (
                      <circle
                        key={`${s.label}-${r}`}
                        cx={px(only[0])}
                        cy={py(only[1])}
                        r={2.5}
                        fill={seriesColor(i)}
                      />
                    );
                  }
                  return (
                    <path
                      key={`${s.label}-${r}`}
                      d={piece
                        .map(
                          ([x, y], k) =>
                            `${k === 0 ? "M" : "L"}${px(x).toFixed(1)} ${py(y).toFixed(1)}`,
                        )
                        .join(" ")}
                      fill="none"
                      stroke={seriesColor(i)}
                      strokeWidth={1.8}
                      strokeDasharray={DASHES[i % DASHES.length]}
                      strokeLinejoin="round"
                    />
                  );
                });
              }
              const d = s.x
                .map((x, k) => ({ x, y: s.y[k] }))
                .filter(
                  (p): p is { x: number; y: number } => p.y !== undefined && Number.isFinite(p.y),
                )
                .map((p, k) => `${k === 0 ? "M" : "L"}${px(p.x).toFixed(1)} ${py(p.y).toFixed(1)}`)
                .join(" ");
              return (
                <path
                  key={s.label}
                  d={d}
                  fill="none"
                  stroke={seriesColor(i)}
                  strokeWidth={1.8}
                  strokeDasharray={DASHES[i % DASHES.length]}
                  strokeLinejoin="round"
                />
              );
            })}
          </g>
          {cursorX !== null && (
            <line
              data-testid="plot-cursor"
              x1={px(cursorX)}
              x2={px(cursorX)}
              y1={M.t}
              y2={H - M.b}
              stroke="var(--accent)"
              strokeWidth={1}
              strokeDasharray="3 3"
            />
          )}
          {readout?.map((r) =>
            r.near && r.x !== undefined && r.y !== undefined && cursorX !== null ? (
              <circle
                key={r.i}
                data-testid="plot-cursor-dot"
                cx={px(r.x)}
                cy={py(r.y)}
                r={4}
                fill={seriesColor(r.i)}
                stroke="var(--paper-raised)"
                strokeWidth={1.5}
              />
            ) : null,
          )}
          {drag && (
            <rect
              data-testid="zoom-box"
              x={px(Math.min(drag.a[0], drag.b[0]))}
              y={py(Math.max(drag.a[1], drag.b[1]))}
              width={Math.abs(px(drag.b[0]) - px(drag.a[0]))}
              height={Math.abs(py(drag.b[1]) - py(drag.a[1]))}
              fill="var(--accent)"
              fillOpacity={0.12}
              stroke="var(--accent)"
            />
          )}
          {overlay?.({
            px,
            py,
            left: M.l,
            right: W - M.r,
            top: M.t,
            bottom: H - M.b,
            xDomain: [x0, x1],
            yDomain: [y0, y1],
          })}
        </svg>
      </div>
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1 px-1 text-xs text-muted">
        {series.map((s, i) => (
          <span key={s.label} className="inline-flex items-center gap-1.5">
            <svg width="26" height="8" aria-hidden="true">
              <line
                x1="0"
                x2="26"
                y1="4"
                y2="4"
                stroke={seriesColor(i)}
                strokeWidth={2}
                strokeDasharray={DASHES[i % DASHES.length]}
              />
            </svg>
            {s.label}
          </span>
        ))}
      </figcaption>
      {interactive && (
        <>
          <ZoomControls
            onIn={() => zoomBy(0.5)}
            onOut={() => zoomBy(2)}
            onReset={() => setZoom(null)}
            zoomed={
              zoom !== null &&
              (zoom.x[0] !== baseX[0] ||
                zoom.x[1] !== baseX[1] ||
                zoom.y[0] !== baseY[0] ||
                zoom.y[1] !== baseY[1])
            }
          />
          <p className="mt-1 min-h-5 text-xs" aria-live="polite" data-testid="plot-readout">
            {readout === null
              ? "Hover, tap or focus the plot and use the arrow keys to read values."
              : readout
                  .map((r) =>
                    r.near && r.x !== undefined && r.y !== undefined
                      ? `${r.label}: ${xLabel} = ${formatValue(r.x)}, ${yLabel} = ${formatValue(r.y)}`
                      : `${r.label}: no sample near ${xLabel} = ${formatValue(cursor ?? 0)}`,
                  )
                  .join(" · ")}
          </p>
        </>
      )}
    </figure>
  );
}
