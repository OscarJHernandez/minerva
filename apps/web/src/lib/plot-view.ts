import { extent } from "@/components/chat/line-plot";
import type { PlotCurve } from "./plot-types";

export interface PlotView {
  xDomain: [number, number];
  yDomain: [number, number];
  /** values lie outside the view: next to a pole the curve is cut at the edge */
  clipped: boolean;
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const at = Math.min(sorted.length - 1, Math.max(0, Math.round(q * (sorted.length - 1))));
  return sorted[at] ?? 0;
}

/**
 * The part of the plane to show. x is the window of the curves. y covers every sample, and 0 for a density or
 * a mass function; but a curve with a pole is unbounded beside it, so its view is cut at the 2nd and 98th
 * percentile of its samples and the curve runs off the edge (and the card says so).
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
      const lo = quantile(finite, 0.02);
      const hi = quantile(finite, 0.98);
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
