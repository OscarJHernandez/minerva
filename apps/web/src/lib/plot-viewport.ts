/** Pure helpers for zooming, panning and reading values off a plot: no DOM, so they are tested directly. */

export type Domain = [number, number];

/** The domain scaled about a centre (default: its middle); a factor below 1 zooms in. */
export function scaleDomain(d: Domain, factor: number, about?: number): Domain {
  const c = about ?? (d[0] + d[1]) / 2;
  return [c + (d[0] - c) * factor, c + (d[1] - c) * factor];
}

/** The domain shifted by a fraction of its own width (negative: towards smaller values). */
export function panDomain(d: Domain, fraction: number): Domain {
  const shift = (d[1] - d[0]) * fraction;
  return [d[0] + shift, d[1] + shift];
}

/** Two numbers as an increasing domain; null when they are not a box (too small, or not finite). */
export function orderedDomain(a: number, b: number, minWidth: number): Domain | null {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  return hi - lo > minWidth ? [lo, hi] : null;
}

/** The point of `points` (sorted or not) whose x is closest to `x`; null for no points. */
export function nearestByX(
  points: ReadonlyArray<readonly [number, number]>,
  x: number,
): readonly [number, number] | null {
  let best: readonly [number, number] | null = null;
  let gap = Infinity;
  for (const p of points) {
    const d = Math.abs(p[0] - x);
    if (d < gap) {
      gap = d;
      best = p;
    }
  }
  return best;
}

/** The sorted distinct x values of several series: the stops a keyboard cursor moves between. */
export function stops(series: ReadonlyArray<ReadonlyArray<readonly [number, number]>>): number[] {
  const xs = new Set<number>();
  for (const s of series) for (const p of s) if (Number.isFinite(p[0])) xs.add(p[0]);
  return Array.from(xs).sort((a, b) => a - b);
}

/** The value of a regular grid cell nearest to (x, y): the engine's own grid value, never an interpolation. */
export function gridValueAt(
  gx: readonly number[],
  gy: readonly number[],
  values: ReadonlyArray<ReadonlyArray<number>>,
  x: number,
  y: number,
): { x: number; y: number; value: number } | null {
  if (gx.length === 0 || gy.length === 0) return null;
  const near = (axis: readonly number[], v: number) =>
    axis.reduce((best, a, i) => (Math.abs(a - v) < Math.abs(axis[best]! - v) ? i : best), 0);
  const i = near(gx, x);
  const j = near(gy, y);
  const value = values[j]?.[i];
  return value === undefined ? null : { x: gx[i]!, y: gy[j]!, value };
}
