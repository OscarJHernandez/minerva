/** A small dependency-free SVG line chart: several series, axes with round ticks, a legend. */

import { useId, type ReactNode, type Ref } from "react";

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
}) {
  const clipId = useId();
  const [x0, x1] =
    xDomain ??
    extent(
      series.flatMap((s) => (s.segments ? s.segments.flatMap((g) => g.map((p) => p[0])) : s.x)),
    );
  const [lo, hi] = extent(
    series.flatMap((s) => (s.segments ? s.segments.flatMap((g) => g.map((p) => p[1])) : s.y)),
  );
  const y0 = yDomain ? yDomain[0] : (yFloor ?? lo);
  const y1 = yDomain ? yDomain[1] : yFloor === undefined ? hi : hi > yFloor ? hi : yFloor + 1;
  const px = (x: number) => M.l + ((x - x0) / (x1 - x0)) * (W - M.l - M.r);
  const py = (y: number) => H - M.b - ((y - y0) / (y1 - y0)) * (H - M.t - M.b);
  const xt = niceTicks(x0, x1);
  const yt = niceTicks(y0, y1);

  return (
    <figure className="mt-2">
      <div className="overflow-x-auto">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={label}
          className="w-full text-muted"
          style={{ minWidth: 380, maxWidth: 640 }}
        >
          <title>{label}</title>
          {yDomain && (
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
          <g clipPath={yDomain ? `url(#${clipId})` : undefined}>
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
    </figure>
  );
}
