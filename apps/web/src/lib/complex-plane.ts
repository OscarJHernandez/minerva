import type {
  ComplexPlaneArgs,
  ContourKind,
  ContourSpec,
  Orientation,
  PlaneWindow,
  Pt,
} from "./complex-plane-types";

const TAU = 2 * Math.PI;

/* ------------------------------------------------------------------ coordinates */

export interface View {
  window: PlaneWindow;
  width: number;
  height: number;
}

export function toPx(view: View, re: number, im: number): Pt {
  const [r0, r1] = view.window.re;
  const [i0, i1] = view.window.im;
  return [((re - r0) / (r1 - r0)) * view.width, ((i1 - im) / (i1 - i0)) * view.height];
}

export function toPlane(view: View, x: number, y: number): Pt {
  const [r0, r1] = view.window.re;
  const [i0, i1] = view.window.im;
  return [r0 + (x / view.width) * (r1 - r0), i1 - (y / view.height) * (i1 - i0)];
}

/** Pixel size of a figure whose plane window keeps its aspect ratio, at most `maxHeight` tall. */
export function figureSize(window: PlaneWindow, width: number, maxHeight = 520): [number, number] {
  const w = window.re[1] - window.re[0];
  const h = window.im[1] - window.im[0];
  let height = (width * h) / w;
  let outWidth = width;
  if (height > maxHeight) {
    outWidth = (width * maxHeight) / height;
    height = maxHeight;
  }
  return [Math.round(outWidth), Math.round(Math.max(height, 40))];
}

/** "Nice" tick values (1, 2, 5 times a power of ten) inside [lo, hi]. */
export function niceTicks(lo: number, hi: number, target = 6): number[] {
  const span = hi - lo;
  if (!(span > 0) || !Number.isFinite(span)) return [];
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
  const out: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) {
    out.push(Number((k * step).toPrecision(12)));
  }
  return out;
}

export function formatNumber(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  return String(Number(v.toPrecision(digits)));
}

/** A component below 1e-25 of max(1, |value|) is round-off: it is shown as 0 (the data keep the raw value). */
export const NOISE_FLOOR = 1e-25;

export function tidyComplex(re: number, im: number): [number, number] {
  const scale = Math.max(1, Math.hypot(re, im));
  return [Math.abs(re) < NOISE_FLOOR * scale ? 0 : re, Math.abs(im) < NOISE_FLOOR * scale ? 0 : im];
}

/** A complex value as LaTeX with round-off components shown as 0, such as `0`, `-1.5708`, `2\,i` or `1.5 + 2\,i`. */
export function complexLatex(re0: number, im0: number, digits = 10): string {
  const [re, im] = tidyComplex(re0, im0);
  const num = (v: number) => {
    const t = formatNumber(v, digits);
    return t.replace(
      /e([+-]?)(\d+)$/,
      (_m, sg: string, d: string) => `\\times 10^{${sg === "-" ? "-" : ""}${Number(d)}}`,
    );
  };
  if (im === 0) return num(re);
  if (re === 0) return `${im < 0 ? "-" : ""}${Math.abs(im) === 1 ? "" : num(Math.abs(im))}\\,i`;
  return `${num(re)} ${im < 0 ? "-" : "+"} ${Math.abs(im) === 1 ? "" : num(Math.abs(im))}\\,i`;
}

export function formatComplex(re0: number, im0: number, digits = 4): string {
  const [re, im] = tidyComplex(re0, im0);
  const sign = im < 0 || Object.is(im, -0) ? "−" : "+";
  return `${formatNumber(re, digits)} ${sign} ${formatNumber(Math.abs(im), digits)}i`;
}

/**
 * A point as a request stored it, for a label and a marker: a pair of numbers, one number, or the text the
 * engine read (`"0.5+14.1347*I"`). The label is the text as written (`*I` shown as `i`), so nothing is
 * rounded; the position is the pair when there is one, else the engine's own reading (`value_at`), else null.
 */
export function readPoint(
  point: unknown,
  engine?: readonly number[] | null,
): { at: Pt | null; label: string } {
  const finitePair = (p: unknown): p is Pt =>
    Array.isArray(p) && p.length === 2 && p.every((v) => typeof v === "number" && isFinite(v));
  const fromEngine = finitePair(engine) ? ([engine[0], engine[1]] as Pt) : null;
  if (typeof point === "number" && isFinite(point))
    return { at: [point, 0], label: formatNumber(point, 15) };
  if (finitePair(point)) return { at: point, label: formatComplex(point[0], point[1], 15) };
  if (Array.isArray(point) && point.length === 2) {
    const [re, im] = point.map((v) => String(v).trim()) as [string, string];
    const plain = /^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/.test(im);
    const label = !plain
      ? `${re} + (${im})i`
      : Number(im) === 0
        ? re
        : `${re}${im.startsWith("-") ? " - " : " + "}${im.replace(/^-/, "")}i`;
    return { at: fromEngine, label };
  }
  if (typeof point === "string" && point.trim()) {
    const label = point
      .trim()
      .replace(/\s*\*\s*I\b/g, "i")
      .replace(/\bI\b/g, "i")
      .replace(/\s*([+-])\s*/g, " $1 ")
      .replace(/^ ([+-]) /, "$1");
    return { at: fromEngine, label };
  }
  return {
    at: fromEngine,
    label: fromEngine ? formatComplex(fromEngine[0], fromEngine[1], 15) : "the point",
  };
}

/* --------------------------------------------------------------------- geometry */

function dist(a: Pt, b: Pt): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function distToSegment(p: Pt, a: Pt, b: Pt): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const len2 = dx * dx + dy * dy;
  if (len2 === 0) return dist(p, a);
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2));
  return dist(p, [a[0] + t * dx, a[1] + t * dy]);
}

/**
 * The winding number of a path about a point, from the angle each segment subtends (the argument
 * principle's sum). It is null when the path is open, or passes through (or within `tol` of) the point,
 * where no winding number exists. This is a preview in the browser; the engine's answer replaces it.
 */
export function windingNumber(path: Pt[], p: Pt, closed: boolean, tol = 1e-9): number | null {
  if (!closed || path.length < 3) return null;
  const pts = path.slice();
  const first = pts[0]!;
  const last = pts[pts.length - 1]!;
  if (dist(first, last) > 1e-12) pts.push(first);
  let total = 0;
  for (let k = 0; k + 1 < pts.length; k++) {
    const a = pts[k]!;
    const b = pts[k + 1]!;
    if (distToSegment(p, a, b) <= tol) return null;
    const ax = a[0] - p[0];
    const ay = a[1] - p[1];
    const bx = b[0] - p[0];
    const by = b[1] - p[1];
    total += Math.atan2(ax * by - ay * bx, ax * bx + ay * by);
  }
  return Math.round(total / TAU) + 0;
}

/** Ramer–Douglas–Peucker: drops points closer than `tol` to the chord (always keeps both ends). */
export function simplifyRdp(points: Pt[], tol: number): Pt[] {
  if (points.length <= 2) return points.slice();
  const keep = new Array<boolean>(points.length).fill(false);
  keep[0] = true;
  keep[points.length - 1] = true;
  const stack: [number, number][] = [[0, points.length - 1]];
  while (stack.length > 0) {
    const [lo, hi] = stack.pop()!;
    let worst = -1;
    let at = -1;
    for (let k = lo + 1; k < hi; k++) {
      const d = distToSegment(points[k]!, points[lo]!, points[hi]!);
      if (d > worst) {
        worst = d;
        at = k;
      }
    }
    if (worst > tol && at > 0) {
      keep[at] = true;
      stack.push([lo, at], [at, hi]);
    }
  }
  return points.filter((_, k) => keep[k]);
}

export interface Handle {
  id: string;
  re: number;
  im: number;
  label: string;
}

/** The handle within `radiusPx` of a pixel position (the nearest one), or null. */
export function hitTest(
  view: View,
  handles: Handle[],
  x: number,
  y: number,
  radiusPx = 14,
): Handle | null {
  let best: Handle | null = null;
  let bestD = radiusPx;
  for (const h of handles) {
    const [hx, hy] = toPx(view, h.re, h.im);
    const d = Math.hypot(hx - x, hy - y);
    if (d <= bestD) {
      best = h;
      bestD = d;
    }
  }
  return best;
}

/* ------------------------------------------------------------- sampling presets */

function arcPoints(c: Pt, r: number, a0: number, a1: number, n?: number): Pt[] {
  const steps = n ?? Math.max(8, Math.ceil((Math.abs(a1 - a0) / TAU) * 96));
  const out: Pt[] = [];
  for (let k = 0; k <= steps; k++) {
    const a = a0 + ((a1 - a0) * k) / steps;
    out.push([c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)]);
  }
  return out;
}

function segment(a: Pt, b: Pt, n = 24): Pt[] {
  const out: Pt[] = [];
  for (let k = 0; k <= n; k++)
    out.push([a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n]);
  return out;
}

/** Joins pieces, dropping the repeated point where one ends and the next begins. */
function chain(...pieces: Pt[][]): Pt[] {
  const out: Pt[] = [];
  for (const piece of pieces) {
    for (const p of piece) {
      const last = out[out.length - 1];
      if (last && dist(last, p) < 1e-12) continue;
      out.push(p);
    }
  }
  return out;
}

export interface Sampled {
  path: Pt[];
  closed: boolean;
}

function orient(s: Sampled, o: Orientation | undefined): Sampled {
  return o === "cw" ? { ...s, path: s.path.slice().reverse() } : s;
}

/** True when the numbers of a spec describe a drawable contour (positive radii, ordered bounds, ...). */
export function specIsValid(spec: ContourSpec): boolean {
  const finite = (...v: number[]) => v.every((x) => Number.isFinite(x));
  switch (spec.kind) {
    case "circle":
    case "arc":
      return finite(spec.radius, ...spec.center) && spec.radius > 0;
    case "rectangle":
      return (
        finite(spec.re_lo, spec.re_hi, spec.im_lo, spec.im_hi) &&
        spec.re_lo < spec.re_hi &&
        spec.im_lo < spec.im_hi
      );
    case "polygon":
      return spec.points.length >= 2 && spec.points.every((p) => finite(...p));
    case "semicircle":
      return finite(spec.center_re, spec.radius) && spec.radius > 0;
    case "indented_semicircle":
      return (
        finite(spec.radius) &&
        spec.radius > 0 &&
        spec.indents.every(
          (i) => finite(i.at, i.eps) && i.eps > 0 && Math.abs(i.at) + i.eps < spec.radius,
        )
      );
    case "keyhole":
      return (
        finite(spec.radius, spec.eps, spec.cut_angle, spec.gap) &&
        spec.eps > 0 &&
        spec.gap >= 0 &&
        spec.gap < spec.eps &&
        spec.eps < spec.radius
      );
    case "wedge":
      return (
        finite(spec.radius, spec.angle) && spec.radius > 0 && spec.angle > 0 && spec.angle <= TAU
      );
    case "dogbone":
      return (
        finite(spec.a, spec.b, spec.eps, spec.gap) &&
        spec.a < spec.b &&
        spec.eps > 0 &&
        spec.gap >= 0 &&
        spec.gap < spec.eps
      );
    case "bromwich":
      return finite(spec.c, spec.height) && spec.height > 0;
    case "hankel":
      return (
        finite(spec.eps, spec.length, spec.cut_angle) && spec.eps > 0 && spec.length > spec.eps
      );
    case "parametric":
      return false;
  }
}

/**
 * The polyline the browser draws for a preset (a preview; the engine samples the path it integrates over).
 * Angles are radians. A parametric contour needs an expression evaluator and has no preview: null.
 */
export function samplePreset(spec: ContourSpec): Sampled | null {
  if (!specIsValid(spec)) return null;
  switch (spec.kind) {
    case "circle":
      return orient(
        { path: arcPoints(spec.center, spec.radius, 0, TAU, 128), closed: true },
        spec.orientation,
      );
    case "arc":
      return {
        path: arcPoints(spec.center, spec.radius, spec.theta_start, spec.theta_end),
        closed: false,
      };
    case "rectangle": {
      const a: Pt = [spec.re_lo, spec.im_lo];
      const b: Pt = [spec.re_hi, spec.im_lo];
      const c: Pt = [spec.re_hi, spec.im_hi];
      const d: Pt = [spec.re_lo, spec.im_hi];
      return orient(
        { path: chain(segment(a, b), segment(b, c), segment(c, d), segment(d, a)), closed: true },
        spec.orientation,
      );
    }
    case "polygon":
      return { path: spec.points.slice(), closed: spec.closed };
    case "semicircle": {
      const c = spec.center_re;
      const R = spec.radius;
      const upper = spec.half === "upper";
      const axis = upper
        ? segment([c - R, 0], [c + R, 0], 48)
        : segment([c + R, 0], [c - R, 0], 48);
      const arc = upper ? arcPoints([c, 0], R, 0, Math.PI) : arcPoints([c, 0], R, Math.PI, TAU);
      // counter-clockwise: upper is the axis then the arc, lower is the arc then the axis
      const path = upper ? chain(axis, arc) : chain(arc, axis);
      return orient({ path, closed: true }, spec.orientation);
    }
    case "indented_semicircle": {
      const R = spec.radius;
      const upper = spec.half === "upper";
      const over = spec.side === "over";
      const indents = spec.indents.slice().sort((p, q) => p.at - q.at);
      const parts: Pt[][] = [];
      let x = -R;
      for (const { at, eps } of indents) {
        parts.push(segment([x, 0], [at - eps, 0], 8));
        // a bump from at-eps to at+eps; over has Im >= 0
        parts.push(
          over
            ? arcPoints([at, 0], eps, Math.PI, 0, 24)
            : arcPoints([at, 0], eps, Math.PI, TAU, 24),
        );
        x = at + eps;
      }
      parts.push(segment([x, 0], [R, 0], 8));
      const axis = chain(...parts);
      // counter-clockwise: the upper half is the axis then the arc over, the lower is the arc under then the axis back
      const path = upper
        ? chain(axis, arcPoints([0, 0], R, 0, Math.PI))
        : chain(arcPoints([0, 0], R, Math.PI, TAU), axis.slice().reverse());
      return orient({ path, closed: true }, spec.orientation);
    }
    case "keyhole": {
      const { radius: R, eps, cut_angle: a, gap: g } = spec;
      const d: Pt = [Math.cos(a), Math.sin(a)];
      const n: Pt = [-d[1], d[0]];
      const at = (t: number, off: number): Pt => [t * d[0] + off * n[0], t * d[1] + off * n[1]];
      const tR = Math.sqrt(R * R - g * g);
      const te = Math.sqrt(eps * eps - g * g);
      const bigA = Math.asin(g / R);
      const smallA = Math.asin(g / eps);
      const path = chain(
        segment(at(te, g), at(tR, g), 24),
        arcPoints([0, 0], R, a + bigA, a + TAU - bigA),
        segment(at(tR, -g), at(te, -g), 24),
        arcPoints([0, 0], eps, a + TAU - smallA, a + smallA, 80),
      );
      return orient({ path, closed: true }, spec.orientation);
    }
    case "wedge": {
      const R = spec.radius;
      const path = chain(
        segment([0, 0], [R, 0], 24),
        arcPoints([0, 0], R, 0, spec.angle),
        segment([R * Math.cos(spec.angle), R * Math.sin(spec.angle)], [0, 0], 24),
      );
      return orient({ path, closed: true }, spec.orientation);
    }
    case "dogbone": {
      const { a, b, eps, gap: g } = spec;
      const phi = Math.asin(g / eps);
      const s = Math.sqrt(eps * eps - g * g);
      // lower line left to right, the long way round b, upper line right to left, the long way round a
      const path = chain(
        segment([a + s, -g], [b - s, -g], 24),
        arcPoints([b, 0], eps, Math.PI + phi, TAU + Math.PI - phi, 96),
        segment([b - s, g], [a + s, g], 24),
        arcPoints([a, 0], eps, phi, TAU - phi, 96),
      );
      return orient({ path, closed: true }, spec.orientation);
    }
    case "bromwich": {
      const c = spec.c;
      let H = spec.height;
      const line = segment([c, -H], [c, H], 48);
      if (spec.close === "none") return orient({ path: line, closed: false }, spec.orientation);
      // with a radius the arc is about the origin (the height follows from it); without, it is the circle of
      // radius `height` about c, as the engine draws it
      const about: Pt = spec.radius != null && spec.radius > Math.abs(c) ? [0, 0] : [c, 0];
      if (about[0] === 0 && spec.radius != null && spec.radius > Math.abs(c))
        H = Math.sqrt(spec.radius ** 2 - c * c);
      const R = about[0] === 0 && about[1] === 0 ? Math.hypot(c, H) : H;
      const ang = Math.atan2(H, c - about[0]);
      const full = segment([c, -H], [c, H], 48);
      // left: the top, through the left half plane, to the bottom (counter-clockwise); right: back through angle 0
      const arc =
        spec.close === "left"
          ? arcPoints(about, R, ang, TAU - ang)
          : arcPoints(about, R, ang, -ang);
      return orient({ path: chain(full, arc), closed: true }, spec.orientation);
    }
    case "hankel": {
      const { eps, length: L, cut_angle: a } = spec;
      const g = Math.min(spec.gap ?? eps / 10, eps * 0.99);
      const phi = Math.asin(g / eps);
      const d: Pt = [Math.cos(a), Math.sin(a)];
      const n: Pt = [-d[1], d[0]];
      const at = (t: number, off: number): Pt => [t * d[0] + off * n[0], t * d[1] + off * n[1]];
      const te = Math.sqrt(eps * eps - g * g);
      const tL = Math.sqrt(L * L - g * g);
      // in along the cut's lower edge, once round the origin, out along its upper edge
      const path = chain(
        segment(at(tL, -g), at(te, -g), 24),
        arcPoints([0, 0], eps, a - TAU + phi, a - phi, 96),
        segment(at(te, g), at(tL, g), 24),
      );
      return orient({ path, closed: false }, spec.orientation);
    }
    case "parametric":
      return null;
  }
}

/* ----------------------------------------------------------------- handles */

const pol = (r: number, a: number, c: Pt = [0, 0]): Pt => [
  c[0] + r * Math.cos(a),
  c[1] + r * Math.sin(a),
];

function h(id: string, label: string, p: Pt): Handle {
  return { id, label, re: p[0], im: p[1] };
}

/** The draggable handles of a preset, each labelled with what moving it changes. */
export function handlesOf(spec: ContourSpec): Handle[] {
  switch (spec.kind) {
    case "circle":
      return [
        h("center", "Centre", spec.center),
        h("radius", "Radius", pol(spec.radius, 0, spec.center)),
      ];
    case "arc":
      return [
        h("center", "Centre", spec.center),
        h(
          "start",
          "Start of the arc (angle and radius)",
          pol(spec.radius, spec.theta_start, spec.center),
        ),
        h("end", "End of the arc (angle)", pol(spec.radius, spec.theta_end, spec.center)),
      ];
    case "rectangle":
      return [
        h("lo", "Lower left corner", [spec.re_lo, spec.im_lo]),
        h("hi", "Upper right corner", [spec.re_hi, spec.im_hi]),
      ];
    case "polygon":
      return spec.points.map((p, k) => h(`v${k}`, `Vertex ${k + 1}`, p));
    case "semicircle":
      return [
        h("center", "Centre on the real axis", [spec.center_re, 0]),
        h("radius", "Radius", [spec.center_re + spec.radius, 0]),
      ];
    case "indented_semicircle": {
      const sign = spec.side === "over" ? 1 : -1;
      return [
        h("radius", "Radius", [spec.radius, 0]),
        ...spec.indents.flatMap((ind, k) => [
          h(`at${k}`, `Indent ${k + 1} position on the real axis`, [ind.at, 0]),
          h(`eps${k}`, `Indent ${k + 1} size`, [ind.at, sign * ind.eps]),
        ]),
      ];
    }
    case "keyhole":
      return [
        h("cut", "Cut direction", pol(spec.radius, spec.cut_angle)),
        h("radius", "Big radius", pol(spec.radius, spec.cut_angle + Math.PI / 2)),
        h("eps", "Small radius", pol(spec.eps, spec.cut_angle + Math.PI / 2)),
      ];
    case "wedge":
      return [h("tip", "Radius and opening angle", pol(spec.radius, spec.angle))];
    case "dogbone":
      return [
        h("a", "Left end of the cut", [spec.a, 0]),
        h("b", "Right end of the cut", [spec.b, 0]),
        h("eps", "Size of the loops", [spec.a, spec.eps]),
      ];
    case "bromwich":
      return [h("top", "Real part c and half height", [spec.c, spec.height])];
    case "hankel":
      return [
        h("cut", "Cut direction and length", pol(spec.length, spec.cut_angle)),
        h("eps", "Small radius", pol(spec.eps, spec.cut_angle + Math.PI / 2)),
      ];
    case "parametric":
      return [];
  }
}

const norm = (a: number) => ((a % TAU) + TAU) % TAU;

/** The spec after the handle `id` is dragged (or moved by keys) to a plane position. */
export function moveHandle(spec: ContourSpec, id: string, re: number, im: number): ContourSpec {
  const len = (c: Pt) => Math.hypot(re - c[0], im - c[1]);
  const ang = (c: Pt) => Math.atan2(im - c[1], re - c[0]);
  switch (spec.kind) {
    case "circle":
      if (id === "center") return { ...spec, center: [re, im] };
      if (id === "radius") return { ...spec, radius: Math.max(len(spec.center), 1e-6) };
      return spec;
    case "arc":
      if (id === "center") return { ...spec, center: [re, im] };
      if (id === "start") {
        const a = ang(spec.center);
        // keep the sweep: the end moves with the start's angle only by user choice, so only the start changes
        return { ...spec, theta_start: a, radius: Math.max(len(spec.center), 1e-6) };
      }
      if (id === "end") {
        // the end angle stays within a turn of the start so the sweep is the one the pointer shows
        let a = ang(spec.center);
        const s = spec.theta_start;
        a = s + (norm(a - s) <= Math.PI ? norm(a - s) : norm(a - s) - TAU);
        return { ...spec, theta_end: a };
      }
      return spec;
    case "rectangle":
      if (id === "lo")
        return {
          ...spec,
          re_lo: Math.min(re, spec.re_hi - 1e-6),
          im_lo: Math.min(im, spec.im_hi - 1e-6),
        };
      if (id === "hi")
        return {
          ...spec,
          re_hi: Math.max(re, spec.re_lo + 1e-6),
          im_hi: Math.max(im, spec.im_lo + 1e-6),
        };
      return spec;
    case "polygon": {
      const k = Number(id.slice(1));
      if (!id.startsWith("v") || !(k >= 0 && k < spec.points.length)) return spec;
      const points = spec.points.slice();
      points[k] = [re, im];
      return { ...spec, points };
    }
    case "semicircle":
      if (id === "center") return { ...spec, center_re: re };
      if (id === "radius")
        return { ...spec, radius: Math.max(Math.abs(re - spec.center_re), 1e-6) };
      return spec;
    case "indented_semicircle": {
      if (id === "radius") return { ...spec, radius: Math.max(Math.hypot(re, im), 1e-6) };
      const m = /^(at|eps)(\d+)$/.exec(id);
      if (!m) return spec;
      const k = Number(m[2]);
      const indents = spec.indents.map((i) => ({ ...i }));
      const cur = indents[k];
      if (!cur) return spec;
      if (m[1] === "at") cur.at = re;
      else cur.eps = Math.max(Math.abs(im), 1e-6);
      return { ...spec, indents };
    }
    case "keyhole": {
      if (id === "cut")
        return {
          ...spec,
          cut_angle: Math.atan2(im, re),
          radius: Math.max(Math.hypot(re, im), 1e-6),
        };
      if (id === "radius")
        return { ...spec, radius: Math.max(Math.hypot(re, im), spec.eps + 1e-6) };
      if (id === "eps") {
        const e = Math.max(Math.hypot(re, im), 1e-6);
        return { ...spec, eps: e, gap: Math.min(spec.gap, e * 0.9) };
      }
      return spec;
    }
    case "wedge":
      if (id === "tip") {
        let a = Math.atan2(im, re);
        if (a <= 0) a += TAU;
        return { ...spec, radius: Math.max(Math.hypot(re, im), 1e-6), angle: a };
      }
      return spec;
    case "dogbone":
      if (id === "a") return { ...spec, a: Math.min(re, spec.b - 1e-6) };
      if (id === "b") return { ...spec, b: Math.max(re, spec.a + 1e-6) };
      if (id === "eps") {
        const e = Math.max(Math.abs(im), 1e-6);
        return { ...spec, eps: e, gap: Math.min(spec.gap, e * 0.9) };
      }
      return spec;
    case "bromwich":
      if (id === "top") return { ...spec, c: re, height: Math.max(Math.abs(im), 1e-6) };
      return spec;
    case "hankel":
      if (id === "cut")
        return {
          ...spec,
          cut_angle: Math.atan2(im, re),
          length: Math.max(Math.hypot(re, im), spec.eps + 1e-6),
        };
      if (id === "eps")
        return { ...spec, eps: Math.min(Math.max(Math.hypot(re, im), 1e-6), spec.length - 1e-6) };
      return spec;
    case "parametric":
      return spec;
  }
}

/* ----------------------------------------------------------- numeric fields */

export interface NumberField {
  key: string;
  label: string;
  value: number;
}

/** The numbers of a spec, each as a field that can be typed; `setField` is its inverse. */
export function fieldsOf(spec: ContourSpec): NumberField[] {
  const f = (key: string, label: string, value: number): NumberField => ({ key, label, value });
  switch (spec.kind) {
    case "circle":
      return [
        f("center_re", "Centre, real part", spec.center[0]),
        f("center_im", "Centre, imaginary part", spec.center[1]),
        f("radius", "Radius", spec.radius),
      ];
    case "arc":
      return [
        f("center_re", "Centre, real part", spec.center[0]),
        f("center_im", "Centre, imaginary part", spec.center[1]),
        f("radius", "Radius", spec.radius),
        f("theta_start", "Start angle (radians)", spec.theta_start),
        f("theta_end", "End angle (radians)", spec.theta_end),
      ];
    case "rectangle":
      return [
        f("re_lo", "Real part, lower", spec.re_lo),
        f("re_hi", "Real part, upper", spec.re_hi),
        f("im_lo", "Imaginary part, lower", spec.im_lo),
        f("im_hi", "Imaginary part, upper", spec.im_hi),
      ];
    case "polygon":
      return [];
    case "semicircle":
      return [
        f("center_re", "Centre on the real axis", spec.center_re),
        f("radius", "Radius", spec.radius),
      ];
    case "indented_semicircle":
      return [
        f("radius", "Radius", spec.radius),
        ...spec.indents.flatMap((i, k) => [
          f(`at${k}`, `Indent ${k + 1} position`, i.at),
          f(`eps${k}`, `Indent ${k + 1} size`, i.eps),
        ]),
      ];
    case "keyhole":
      return [
        f("radius", "Big radius", spec.radius),
        f("eps", "Small radius", spec.eps),
        f("cut_angle", "Cut angle (radians)", spec.cut_angle),
        f("gap", "Gap beside the cut", spec.gap),
      ];
    case "wedge":
      return [
        f("radius", "Radius", spec.radius),
        f("angle", "Opening angle (radians)", spec.angle),
      ];
    case "dogbone":
      return [
        f("a", "Left end of the cut", spec.a),
        f("b", "Right end of the cut", spec.b),
        f("eps", "Size of the loops", spec.eps),
        f("gap", "Gap beside the cut", spec.gap),
      ];
    case "bromwich":
      return [
        f("c", "Real part c", spec.c),
        f("height", "Half height", spec.height),
        ...(spec.close !== "none"
          ? [f("radius", "Closing radius (optional)", spec.radius ?? NaN)]
          : []),
      ];
    case "hankel":
      return [
        f("eps", "Small radius", spec.eps),
        f("length", "Length", spec.length),
        f("cut_angle", "Cut angle (radians)", spec.cut_angle),
      ];
    case "parametric":
      return [f("t_lo", "t from", spec.t_lo), f("t_hi", "t to", spec.t_hi)];
  }
}

export function setField(spec: ContourSpec, key: string, value: number): ContourSpec {
  if (spec.kind === "circle" || spec.kind === "arc") {
    if (key === "center_re") return { ...spec, center: [value, spec.center[1]] };
    if (key === "center_im") return { ...spec, center: [spec.center[0], value] };
  }
  if (spec.kind === "indented_semicircle") {
    const m = /^(at|eps)(\d+)$/.exec(key);
    if (m) {
      const k = Number(m[2]);
      return {
        ...spec,
        indents: spec.indents.map((i, j) => (j === k ? { ...i, [m[1]!]: value } : i)),
      };
    }
  }
  return { ...spec, [key]: value } as ContourSpec;
}

/* -------------------------------------------------------------- presets list */

export const CONTOUR_KINDS: { kind: ContourKind; label: string }[] = [
  { kind: "circle", label: "Circle" },
  { kind: "arc", label: "Arc" },
  { kind: "rectangle", label: "Rectangle" },
  { kind: "semicircle", label: "Semicircle" },
  { kind: "indented_semicircle", label: "Indented semicircle" },
  { kind: "keyhole", label: "Keyhole" },
  { kind: "wedge", label: "Wedge" },
  { kind: "dogbone", label: "Dogbone" },
  { kind: "bromwich", label: "Bromwich" },
  { kind: "hankel", label: "Hankel" },
  { kind: "parametric", label: "Parametric" },
];

/** Whether a kind has a ccw/cw choice in the engine. */
export function hasOrientation(kind: ContourKind): boolean {
  return !["arc", "polygon", "parametric"].includes(kind);
}

/**
 * A starting position for a preset, scaled to the window. These are NOT the user's numbers: the editor
 * says so until the user moves a handle, types a value or accepts the position.
 */
export function startingSpec(kind: ContourKind, w: PlaneWindow): ContourSpec {
  const cx = (w.re[0] + w.re[1]) / 2;
  const cy = (w.im[0] + w.im[1]) / 2;
  const half = Math.min(w.re[1] - w.re[0], w.im[1] - w.im[0]) / 2;
  const r = Number((half / 2).toPrecision(2));
  const c: Pt = [Number(cx.toPrecision(3)), Number(cy.toPrecision(3))];
  switch (kind) {
    case "circle":
      return { kind, center: c, radius: r };
    case "arc":
      return { kind, center: c, radius: r, theta_start: 0, theta_end: Math.PI };
    case "rectangle":
      return { kind, re_lo: c[0] - r, re_hi: c[0] + r, im_lo: c[1] - r, im_hi: c[1] + r };
    case "polygon":
      return { kind, points: [], closed: false };
    case "semicircle":
      return { kind, center_re: c[0], radius: r, half: "upper" };
    case "indented_semicircle":
      return {
        kind,
        radius: r * 1.6,
        half: "upper",
        side: "over",
        indents: [{ at: 0, eps: r / 5 }],
      };
    case "keyhole":
      return { kind, radius: r * 1.6, eps: r / 4, cut_angle: 0, gap: r / 20 };
    case "wedge":
      return { kind, radius: r * 1.6, angle: Math.PI / 3 };
    case "dogbone":
      return { kind, a: -r, b: r, eps: r / 4, gap: r / 20 };
    case "bromwich":
      return {
        kind,
        c: Number((r / 2).toPrecision(2)),
        height: r * 1.6,
        close: "none",
        radius: null,
      };
    case "hankel":
      return { kind, eps: r / 4, length: r * 1.8, cut_angle: Math.PI };
    case "parametric":
      return { kind, z_of_t: "", t_lo: 0, t_hi: TAU, closed: true };
  }
}

/** Reverses the direction a contour is traversed: the orientation of a preset, the vertex order of a polygon. */
export function reversed(spec: ContourSpec): ContourSpec {
  if (spec.kind === "polygon") return { ...spec, points: spec.points.slice().reverse() };
  if (spec.kind === "arc")
    return { ...spec, theta_start: spec.theta_end, theta_end: spec.theta_start };
  if (hasOrientation(spec.kind)) {
    const o = (spec as { orientation?: Orientation }).orientation;
    return { ...spec, orientation: o === "cw" ? "ccw" : "cw" } as ContourSpec;
  }
  return spec;
}

/** `count` arrowheads evenly spaced by arc length along a sampled path, each pointing along it. */
export function arrowsAlong(path: Pt[], count: number): { at: Pt; dir: Pt }[] {
  if (path.length < 2 || count < 1) return [];
  const cum: number[] = [0];
  for (let i = 1; i < path.length; i++) cum.push(cum[i - 1]! + dist(path[i - 1]!, path[i]!));
  const total = cum[cum.length - 1]!;
  if (!(total > 0)) return [];
  const out: { at: Pt; dir: Pt }[] = [];
  let i = 0;
  for (let k = 0; k < count; k++) {
    const target = ((k + 0.5) / count) * total;
    while (i < path.length - 2 && cum[i + 1]! < target) i++;
    const a = path[i]!;
    const b = path[i + 1]!;
    const d = dist(a, b);
    if (d === 0) continue;
    const u = Math.max(0, Math.min(1, (target - cum[i]!) / d));
    out.push({
      at: [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u],
      dir: [(b[0] - a[0]) / d, (b[1] - a[1]) / d],
    });
  }
  return out;
}

/** Arrows along a sampled path (about `count`, at midpoints of segments) for a live preview. */
export function previewArrows(path: Pt[], count = 4): { at: Pt; dir: Pt }[] {
  if (path.length < 2) return [];
  const out: { at: Pt; dir: Pt }[] = [];
  for (let k = 1; k <= count; k++) {
    const i = Math.min(path.length - 2, Math.floor(((k - 0.5) / count) * (path.length - 1)));
    const a = path[i]!;
    const b = path[i + 1]!;
    const d = dist(a, b);
    if (d === 0) continue;
    out.push({
      at: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
      dir: [(b[0] - a[0]) / d, (b[1] - a[1]) / d],
    });
  }
  return out;
}

/**
 * The magnitude a byte of the grid stands for: the engine's rule is byte = round(255 * (2/pi) * atan(log1p|f| / 2)),
 * so |f| = expm1(2 tan(pi * byte / 510)). 255 means infinite or too large to say; the value is quantised to 256 levels.
 */
export function magnitudeFromByte(byte: number): number | null {
  if (byte >= 255) return null;
  if (byte <= 0) return 0;
  return Math.expm1(2 * Math.tan((Math.PI * byte) / 510));
}

/** Decodes base64 into bytes (browser and jsdom both have atob). */
export function decodeB64(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let k = 0; k < bin.length; k++) out[k] = bin.charCodeAt(k);
  return out;
}

/** Whether a spec can be sent to the engine: a preset with drawable numbers, or a parametric one with its expression. */
export function specIsSendable(spec: ContourSpec): boolean {
  if (spec.kind === "parametric") {
    return (
      spec.z_of_t.trim() !== "" &&
      Number.isFinite(spec.t_lo) &&
      Number.isFinite(spec.t_hi) &&
      spec.t_lo < spec.t_hi
    );
  }
  return specIsValid(spec);
}

/** The browser's winding numbers of a path about each point (null where none exists), marked as a preview. */
export function previewWinding(
  path: Pt[],
  closed: boolean,
  points: { re: number; im: number }[],
): { point_index: number; n: number | null; preview: true }[] {
  return points.map((p, k) => ({
    point_index: k,
    n: windingNumber(path, [p.re, p.im], closed, 1e-9),
    preview: true as const,
  }));
}

/* ------------------------------------------------------------------ a stored request, and a window to frame a contour */

const PLAIN_NUMBER = /^\s*[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?\s*$/;

/** `"-3"` is -3; anything that is not a plain number (`"pi/2"`, a name) is left as it was. */
function plainNumber<T>(value: T): T | number {
  return typeof value === "string" && PLAIN_NUMBER.test(value) ? Number(value) : value;
}

function numbersIn(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(numbersIn);
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value as Record<string, unknown>).map(([k, v]) => [
        k,
        k === "z_of_t" ? v : numbersIn(v),
      ]),
    );
  }
  return plainNumber(value);
}

/**
 * A request as a card stored it: the engine keeps every number as text, so a conversation stored before the
 * server wrote numbers has `{"re": ["-3", "3"]}`. The window, the contour's numbers and the branch angles
 * become numbers; the expression and the user's values (`parameters`) stay text. A window that is not two
 * pairs of finite numbers is dropped (the card then frames the contour itself).
 */
export function readRequest(request: ComplexPlaneArgs | undefined): ComplexPlaneArgs | undefined {
  if (!request) return request;
  const out: Record<string, unknown> = { ...request };
  if (out.window) {
    const w = numbersIn(out.window) as { re?: unknown; im?: unknown };
    const ok = (p: unknown): p is [number, number] =>
      Array.isArray(p) && p.length === 2 && p.every((v) => typeof v === "number" && isFinite(v));
    if (ok(w.re) && ok(w.im) && w.re[0] < w.re[1] && w.im[0] < w.im[1]) out.window = w;
    else delete out.window;
  }
  if (out.contour) {
    const c = numbersIn(out.contour) as Record<string, unknown>;
    // a point stored as one number (`"center": 0`) is the pair [n, 0]; any other point that is not a finite
    // pair (text the engine read, `"2+i"`) cannot be drawn as a handle, so the contour is left off the figure
    const pair = (p: unknown): [number, number] | null =>
      typeof p === "number" && isFinite(p)
        ? [p, 0]
        : Array.isArray(p) && p.length === 2 && p.every((v) => typeof v === "number" && isFinite(v))
          ? (p as [number, number])
          : null;
    let drawable = true;
    if ("center" in c && c.center !== undefined) {
      const at = pair(c.center);
      if (at) c.center = at;
      else drawable = false;
    }
    if (Array.isArray(c.points)) {
      const pts = c.points.map(pair);
      if (pts.every((p) => p !== null)) c.points = pts;
      else drawable = false;
    }
    if (drawable) out.contour = c;
    else delete out.contour;
  }
  if (out.branch_cuts) out.branch_cuts = numbersIn(out.branch_cuts);
  return out as unknown as ComplexPlaneArgs;
}

/**
 * A window that frames a contour and the marked points, for a card whose user gave none. Display only: no
 * picture is computed for it, and it is never sent to the engine as the user's window.
 */
export function framingWindow(
  path: Pt[] | null | undefined,
  points: { re: number; im: number }[],
): PlaneWindow | null {
  const xs: number[] = [];
  const ys: number[] = [];
  for (const [re, im] of path ?? []) {
    if (isFinite(re) && isFinite(im)) {
      xs.push(re);
      ys.push(im);
    }
  }
  if (xs.length === 0) return null;
  for (const p of points) {
    if (isFinite(p.re) && isFinite(p.im)) {
      xs.push(p.re);
      ys.push(p.im);
    }
  }
  const lo = [Math.min(...xs), Math.min(...ys)] as const;
  const hi = [Math.max(...xs), Math.max(...ys)] as const;
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], 1e-6);
  const pad = (a: number, b: number): [number, number] => {
    const half = Math.max((b - a) / 2 + 0.2 * span, 0.25 * span);
    return [(a + b) / 2 - half, (a + b) / 2 + half];
  };
  return { re: pad(lo[0], hi[0]), im: pad(lo[1], hi[1]) };
}
