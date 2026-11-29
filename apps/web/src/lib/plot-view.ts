import { extent } from "@/components/chat/line-plot";
import type { PlotCurve } from "./plot-types";

export interface PlotView {
  xDomain: [number, number];
  yDomain: [number, number];
  /** values lie outside the view: next to a pole the curve is cut at the edge */
  clipped: boolean;
}

/**
 * The value below which a fraction `q` of the curve's x-length lies. Each sample counts for the x-spacing around it,
 * so the many samples refinement packs next to a pole (all of them huge) count for almost nothing.
 */
function weightedQuantile(points: Array<[number, number]>, q: number): number {
  const items = points
    .filter(([, y]) => Number.isFinite(y))
    .map(([, y], i, all) => {
      const prev = all[i - 1]?.[0] ?? points[0]?.[0] ?? 0;
      const next = all[i + 1]?.[0] ?? points[points.length - 1]?.[0] ?? 0;
      return { y, w: Math.max(0, (next - prev) / 2) };
    })
    .sort((a, b) => a.y - b.y);
  const total = items.reduce((sum, it) => sum + it.w, 0);
  if (items.length === 0) return 0;
  if (total <= 0) return items[Math.round(q * (items.length - 1))]?.y ?? 0;
  let acc = 0;
  for (const it of items) {
    acc += it.w;
    if (acc >= q * total) return it.y;
  }
  return items[items.length - 1]?.y ?? 0;
}

/**
 * The part of the plane to show. x is the window of the curves. y covers every sample, and 0 for a density or
 * a mass function; but a curve with a pole is unbounded beside it, so its view is cut at the 10th and 90th
 * percentile of its x-length (each sample weighted by its x-spacing) and the curve runs off the edge (and the card says so).
 */
export function plotView(curves: PlotCurve[]): PlotView {
  const xs = curves.flatMap((c) => [c.lower, c.upper]);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const ys: number[] = [];
  let clipped = false;
  for (const c of curves) {
    const values = (c.kind === "mass" ? c.mass : c.segments.flat()).map((p) => p[1]);
    const finite = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
    if (c.kind === "function" && c.excluded.some((e) => e.reason === "pole") && finite.length > 8) {
      const runs = c.segments.map((seg) => seg.map((p) => [p[0], p[1]] as [number, number]));
      const lo = Math.min(...runs.map((run) => weightedQuantile(run, 0.1)));
      const hi = Math.max(...runs.map((run) => weightedQuantile(run, 0.9)));
      const margin = (hi - lo) * 0.25 || 1;
      const view: [number, number] = [lo - margin, hi + margin];
      if ((finite[0] ?? lo) < view[0] || (finite[finite.length - 1] ?? hi) > view[1]) {
        clipped = true;
      }
      ys.push(...view);
    } else {
      ys.push(...finite);
    }
    if (c.kind !== "function") ys.push(0);
  }
  const [y0, y1] = extent(ys);
  return {
    xDomain: x0 < x1 ? [x0, x1] : [x0 - 1, x1 + 1],
    yDomain: [y0, y1],
    clipped,
  };
}
