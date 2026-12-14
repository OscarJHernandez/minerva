import { specIsSendable, specIsValid } from "./complex-plane";
import type {
  ComplexPlaneArgs,
  ContourSpec,
  Half,
  Orientation,
  PlaneWindow,
  Pt,
} from "./complex-plane-types";

/**
 * The complex-plane workbench is one piece of text. This module reads it into a model, plans the engine
 * requests it asks for, and writes a contour or a request back as text (so dragging a handle rewrites
 * the line it belongs to). Nothing here fills in a number: a statement with a number missing is reported
 * in a sentence that names it, and the user's own text is the only source of every value.
 *
 * One statement per line, or several separated by `;`; `#` starts a comment.
 *
 *   f = 1/(z^2+1)                      the function (text syntax; a backslash makes it LaTeX)
 *   a = 2                              the value of another symbol
 *   window -3..3, -3..3                real range, imaginary range
 *   resolution 160                     optional, 32 to 320
 *   cut log|sqrt|pow 2*pi              a branch cut direction in radians
 *   contour <contour>                  see CONTOUR_FORMS
 *   integrate | winding                ask the engine about the contour
 *   residue at 0 terms 3               residue at a point, optionally with Laurent terms
 *   value at 1+2i                      f at a point, evaluated numerically (several allowed)
 *   levels                             level lines of |f| on the picture
 */

export const CONTOUR_FORMS: { kind: string; form: string }[] = [
  { kind: "circle", form: "|z - c| = r" },
  { kind: "arc", form: "arc |z - c| = r from a to b" },
  { kind: "rectangle", form: "rectangle re_lo..re_hi, im_lo..im_hi" },
  { kind: "polygon", form: "polygon p1, p2, p3 [closed]" },
  { kind: "semicircle", form: "semicircle upper|lower center x radius r" },
  {
    kind: "indented_semicircle",
    form: "indented upper|lower over|under radius r indent x eps e",
  },
  { kind: "keyhole", form: "keyhole radius R eps e cut a gap g" },
  { kind: "wedge", form: "wedge radius r angle a" },
  { kind: "dogbone", form: "dogbone a x b y eps e gap g" },
  { kind: "bromwich", form: "bromwich c x height h [close left|right radius r]" },
  { kind: "hankel", form: "hankel eps e length l cut a [gap g]" },
  { kind: "parametric", form: "z(t) = exp(I*t) for t in 0..2*pi [closed]" },
];

/* ------------------------------------------------------------------ numbers */

type C = Pt;

const IDENT = new Set(["i", "I", "pi"]);

/** A number or complex number: digits, `pi`, `i`, `+ - * /` and parentheses. Null when it is not one. */
export function evalComplex(src: string): C | null {
  const toks: string[] = [];
  const re = /\s*(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|[A-Za-z]+|[-+*/()])/y;
  let pos = 0;
  const s = src.trim();
  if (s === "") return null;
  while (pos < s.length) {
    re.lastIndex = pos;
    const m = re.exec(s);
    if (!m) return null;
    toks.push(m[1]!);
    pos = re.lastIndex;
    while (pos < s.length && /\s/.test(s[pos]!)) pos++;
  }
  let k = 0;
  const peek = () => toks[k];
  const isNum = (t: string | undefined) => t !== undefined && /^[\d.]/.test(t);
  const mul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const div = (a: C, b: C): C | null => {
    const d = b[0] * b[0] + b[1] * b[1];
    if (d === 0) return null;
    return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
  };
  let failed = false;
  function atom(): { v: C; literal: boolean } {
    const t = toks[k++];
    if (t === undefined) {
      failed = true;
      return { v: [0, 0], literal: false };
    }
    if (isNum(t)) return { v: [Number(t), 0], literal: true };
    if (t === "i" || t === "I") return { v: [0, 1], literal: false };
    if (t === "pi") return { v: [Math.PI, 0], literal: false };
    if (t === "(") {
      const v = expr();
      if (toks[k++] !== ")") failed = true;
      return { v, literal: false };
    }
    failed = true;
    return { v: [0, 0], literal: false };
  }
  function unary(): { v: C; literal: boolean } {
    if (peek() === "-") {
      k++;
      const u = unary();
      return { v: [-u.v[0], -u.v[1]], literal: false };
    }
    if (peek() === "+") {
      k++;
      return unary();
    }
    return atom();
  }
  function term(): C {
    let { v, literal } = unary();
    for (;;) {
      const t = peek();
      if (t === "*" || t === "/") {
        k++;
        const r = unary();
        if (t === "*") v = mul(v, r.v);
        else {
          const q = div(v, r.v);
          if (q === null) {
            failed = true;
            return v;
          }
          v = q;
        }
        literal = false;
      } else if (literal && t !== undefined && (IDENT.has(t) || t === "(")) {
        // `2i`, `2pi`, `2(1+i)`: a number written directly against a constant or a bracket
        const r = unary();
        v = mul(v, r.v);
        literal = false;
      } else return v;
    }
  }
  function expr(): C {
    let v = term();
    for (;;) {
      const t = peek();
      if (t === "+" || t === "-") {
        k++;
        const r = term();
        v = t === "+" ? [v[0] + r[0], v[1] + r[1]] : [v[0] - r[0], v[1] - r[1]];
      } else return v;
    }
  }
  const v = expr();
  if (failed || k !== toks.length || !Number.isFinite(v[0]) || !Number.isFinite(v[1])) return null;
  return [v[0] + 0, v[1] + 0];
}

export function evalReal(src: string): number | null {
  const v = evalComplex(src);
  if (!v || Math.abs(v[1]) > 1e-12 * Math.max(1, Math.abs(v[0]))) return null;
  return v[0];
}

/** Numbers as written back: short, but exact enough that text -> spec -> text is stable. */
export function fmtNum(v: number): string {
  if (!Number.isFinite(v)) return "0";
  const r = Number(v.toPrecision(12));
  return Object.is(r, -0) ? "0" : String(r);
}

export function fmtComplex(p: Pt): string {
  const [re, im] = p;
  if (im === 0) return fmtNum(re);
  const imag = (v: number) => (Math.abs(v) === 1 ? "i" : `${fmtNum(Math.abs(v))}i`);
  if (re === 0) return `${v_sign(im)}${imag(im)}`;
  return `${fmtNum(re)}${im < 0 ? "-" : "+"}${imag(im)}`;
}
const v_sign = (v: number) => (v < 0 ? "-" : "");

/* --------------------------------------------------------------- the model */

export interface TextProblem {
  /** 1-based line of the text */
  line: number;
  message: string;
}

export interface ContourStatement {
  line: number;
  seg: number;
  /** written without the word `contour` (a bare `polygon ...`) */
  bare: boolean;
  /** null when a number is missing or unreadable; the problem list says which */
  spec: ContourSpec | null;
  /** the engine can be asked about it */
  ready: boolean;
}

export interface ResidueStatement {
  line: number;
  point: Pt;
  /** the digits as typed, when the point is a plain literal (sent to the engine instead of `point`) */
  exact?: [string, string];
  terms?: number;
}

export interface ValueStatement {
  line: number;
  point: Pt;
  /** the digits as typed, when the point is a plain literal (sent to the engine instead of `point`) */
  exact?: [string, string];
}

export interface TextModel {
  expression: string | null;
  format: "text" | "latex";
  parameters: Record<string, string>;
  window: PlaneWindow | null;
  resolution: number | null;
  branchCuts: NonNullable<ComplexPlaneArgs["branch_cuts"]>;
  contour: ContourStatement | null;
  integrate: boolean;
  winding: boolean;
  levels: boolean;
  residues: ResidueStatement[];
  values: ValueStatement[];
  problems: TextProblem[];
  /** the text holds at least one statement */
  hasStatements: boolean;
}

interface Stmt {
  line: number;
  seg: number;
  text: string;
}

function splitLine(line: string): { segs: string[]; comment: string } {
  const hash = line.indexOf("#");
  const body = hash >= 0 ? line.slice(0, hash) : line;
  const comment = hash >= 0 ? line.slice(hash) : "";
  return { segs: body.split(";"), comment };
}

function statementsOf(text: string): Stmt[] {
  const out: Stmt[] = [];
  text
    .replace(/\r/g, "")
    .split("\n")
    .forEach((line, n) => {
      splitLine(line).segs.forEach((seg, k) => {
        const t = seg.trim();
        if (t !== "") out.push({ line: n, seg: k, text: t });
      });
    });
  return out;
}

const KIND_WORDS = [
  "circle",
  "arc",
  "rectangle",
  "polygon",
  "semicircle",
  "indented",
  "keyhole",
  "wedge",
  "dogbone",
  "bromwich",
  "hankel",
];

const NUMBER_TEXT = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;

type Parsed<T> = { ok: true; value: T } | { ok: false; message: string };
const fail = <T>(message: string): Parsed<T> => ({ ok: false, message });

function realOf(src: string, what: string): Parsed<number> {
  const v = evalReal(src);
  return v === null
    ? fail(`${what} “${src.trim()}” is not a number I can read`)
    : { ok: true, value: v };
}

function complexOf(src: string, what: string): Parsed<Pt> {
  const v = evalComplex(src);
  return v === null
    ? fail(`${what} “${src.trim()}” is not a complex number I can read`)
    : { ok: true, value: v };
}

const LITERAL = String.raw`(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?`;
const PURE_IMAG = new RegExp(`^([-+]?)(${LITERAL})?\\*?[iI]$`);
const FULL = new RegExp(`^([-+]?${LITERAL})([-+])(${LITERAL})?\\*?[iI]$`);
const REAL = new RegExp(`^[-+]?${LITERAL}$`);

/**
 * The digits of a point written as a plain literal (`2`, `3i`, `0.5+14.134725141734693790i`, `1 - 2*i`), as
 * the pair of texts the engine reads exactly. A JavaScript number keeps about 17 digits, so a typed point must
 * not go through one. Null for anything else (`pi/2 + i`), which is evaluated here as before.
 */
export function literalPoint(src: string): [string, string] | null {
  const s = src.replace(/\s+/g, "");
  const plus = (t: string) => t.replace(/^\+/, "");
  let m = PURE_IMAG.exec(s);
  if (m) return ["0", `${m[1] === "-" ? "-" : ""}${m[2] ?? "1"}`];
  m = FULL.exec(s);
  if (m) return [plus(m[1]!), `${m[2] === "-" ? "-" : ""}${m[3] ?? "1"}`];
  if (REAL.test(s)) return [plus(s), "0"];
  return null;
}

/** A point for a line of text or a label: the digits as typed when there are any, else the number. */
export function pointText(point: Pt | [string, string], exact?: [string, string]): string {
  const p = exact ?? point;
  if (typeof p[0] === "number") return fmtComplex(p as Pt);
  const [re, im] = p as [string, string];
  const imag = (v: string) => (v === "1" ? "i" : v === "-1" ? "-i" : `${v}i`);
  if (Number(im) === 0) return re;
  if (Number(re) === 0) return imag(im);
  return `${re}${im.startsWith("-") ? "" : "+"}${imag(im)}`;
}

function rangeOf(src: string, what: string): Parsed<[number, number]> {
  const at = src.indexOf("..");
  if (at < 0) return fail(`${what} needs a range written lo..hi`);
  const lo = realOf(src.slice(0, at), `The lower end of ${what}`);
  if (!lo.ok) return lo;
  const hi = realOf(src.slice(at + 2), `The upper end of ${what}`);
  if (!hi.ok) return hi;
  return { ok: true, value: [lo.value, hi.value] };
}

/** `|z - c|` -> c (the part between the bars). */
function centreOf(inside: string): Parsed<Pt> {
  const m = /^z\s*(.*)$/.exec(inside.trim());
  if (!m) return fail("a circle is written |z - c| = r");
  const rest = m[1]!.trim();
  if (rest === "") return { ok: true, value: [0, 0] };
  const sign = rest[0];
  if (sign !== "-" && sign !== "+") return fail("a circle is written |z - c| = r");
  const c = complexOf(rest.slice(1), "The centre");
  if (!c.ok) return c;
  return { ok: true, value: sign === "-" ? c.value : [0 - c.value[0] + 0, 0 - c.value[1] + 0] };
}

const CIRCLE_USAGE = "contour circle needs a radius: write |z - c| = r (for example |z - i| = 1)";

interface Pair {
  key: string;
  value: string;
}

/** Splits `key value key value` at the given key words (a value runs to the next key). */
function readPairs(rest: string, keys: string[]): Parsed<{ lead: string; pairs: Pair[] }> {
  const re = new RegExp(`(?:^|\\s)(${keys.join("|")})(?=\\s|$)`, "g");
  const hits: { key: string; start: number; end: number }[] = [];
  let m: RegExpExecArray | null;
  while ((m = re.exec(rest)) !== null) {
    const key = m[1]!;
    const start = m.index + m[0].length - key.length;
    hits.push({ key, start, end: start + key.length });
  }
  const lead = rest.slice(0, hits[0]?.start ?? rest.length).trim();
  const pairs = hits.map((h, k) => ({
    key: h.key,
    value: rest.slice(h.end, hits[k + 1]?.start ?? rest.length).trim(),
  }));
  return { ok: true, value: { lead, pairs } };
}

interface KindSpec {
  /** words that take a number (or a number pair) */
  numbers: { key: string; need: string }[];
  /** words with a word value or none: flags */
  flags: string[];
  usage: string;
}

const KEYED: Record<string, KindSpec> = {
  semicircle: {
    numbers: [
      { key: "center", need: "center (a point on the real axis)" },
      { key: "radius", need: "radius" },
    ],
    flags: ["upper", "lower", "cw", "ccw"],
    usage: "contour semicircle upper|lower center x radius r",
  },
  indented: {
    numbers: [{ key: "radius", need: "radius" }],
    flags: ["upper", "lower", "over", "under", "cw", "ccw"],
    usage: "contour indented upper|lower over|under radius r [indent x eps e ...]",
  },
  keyhole: {
    numbers: [
      { key: "radius", need: "radius (the big circle)" },
      { key: "eps", need: "eps (the small circle)" },
      { key: "cut", need: "cut (the angle of the cut, in radians)" },
      { key: "gap", need: "gap (the distance of the legs from the cut)" },
    ],
    flags: ["cw", "ccw"],
    usage: "contour keyhole radius R eps e cut a gap g",
  },
  wedge: {
    numbers: [
      { key: "radius", need: "radius" },
      { key: "angle", need: "angle (the opening, in radians)" },
    ],
    flags: ["cw", "ccw"],
    usage: "contour wedge radius r angle a",
  },
  dogbone: {
    numbers: [
      { key: "a", need: "a (the left end of the cut)" },
      { key: "b", need: "b (the right end of the cut)" },
      { key: "eps", need: "eps (the size of the loops)" },
      { key: "gap", need: "gap (the distance of the legs from the cut)" },
    ],
    flags: ["cw", "ccw"],
    usage: "contour dogbone a x b y eps e gap g",
  },
  bromwich: {
    numbers: [
      { key: "c", need: "c (the real part of the line)" },
      { key: "height", need: "height (the half height)" },
    ],
    flags: ["cw", "ccw"],
    usage: "contour bromwich c x height h [close left|right radius r]",
  },
  hankel: {
    numbers: [
      { key: "eps", need: "eps (the small circle)" },
      { key: "length", need: "length (of the legs)" },
      { key: "cut", need: "cut (the angle of the cut, in radians)" },
    ],
    flags: ["cw", "ccw"],
    usage: "contour hankel eps e length l cut a [gap g]",
  },
};

function orientationOf(words: string[]): Orientation | undefined {
  return words.includes("cw") ? "cw" : undefined;
}

type ContourRead = { spec: ContourSpec | null; message?: string };

function contourFromKeys(word: string, rest: string): ContourRead {
  const def = KEYED[word]!;
  const optional = word === "bromwich" ? ["close", "radius"] : word === "hankel" ? ["gap"] : [];
  const keys = [
    ...def.numbers.map((n) => n.key),
    ...optional,
    ...def.flags,
    ...(word === "indented" ? ["indent", "eps"] : []),
  ];
  const read = readPairs(rest, keys);
  if (!read.ok) return { spec: null, message: read.message };
  const { lead, pairs } = read.value;
  if (lead !== "")
    return { spec: null, message: `contour ${word}: I did not read “${lead}”. Write ${def.usage}` };
  const flagWords = pairs
    .filter((p) => def.flags.includes(p.key) && p.value === "")
    .map((p) => p.key);
  const stray = pairs.find((p) => def.flags.includes(p.key) && p.value !== "");
  if (stray)
    return {
      spec: null,
      message: `contour ${word}: I did not read “${stray.value}” after ${stray.key}. Write ${def.usage}`,
    };
  const get = (key: string) => pairs.filter((p) => p.key === key);
  const nums: Record<string, number> = {};
  const missing: string[] = [];
  for (const n of [
    ...def.numbers,
    ...optional.filter((o) => o !== "close").map((key) => ({ key, need: key })),
  ]) {
    const hits = get(n.key);
    const isOptional = optional.includes(n.key);
    if (hits.length === 0 || hits[0]!.value === "") {
      if (!isOptional) missing.push(n.need);
      continue;
    }
    if (hits.length > 1)
      return { spec: null, message: `contour ${word}: ${n.key} is written twice` };
    const v = realOf(hits[0]!.value, `The ${n.key}`);
    if (!v.ok) return { spec: null, message: `contour ${word}: ${v.message}` };
    nums[n.key] = v.value;
  }
  if (missing.length > 0) {
    return {
      spec: null,
      message: `contour ${word} needs ${missing.join(", ")}: write ${def.usage}. The numbers are yours to choose`,
    };
  }
  const orientation = orientationOf(flagWords);
  const o = orientation ? { orientation } : {};
  const choose = <T extends string>(a: T, b: T): T | "missing" | "both" => {
    const x = flagWords.includes(a);
    const y = flagWords.includes(b);
    return x && y ? "both" : x ? a : y ? b : "missing";
  };
  switch (word) {
    case "semicircle": {
      const half = choose<Half>("upper", "lower");
      if (half === "missing" || half === "both")
        return {
          spec: null,
          message: `contour semicircle needs exactly one of upper or lower: write ${def.usage}`,
        };
      return {
        spec: { kind: "semicircle", center_re: nums.center!, radius: nums.radius!, half, ...o },
      };
    }
    case "indented": {
      const half = choose<Half>("upper", "lower");
      const side = choose<"over" | "under">("over", "under");
      if (half === "missing" || half === "both" || side === "missing" || side === "both")
        return {
          spec: null,
          message: `contour indented needs exactly one of upper or lower and one of over or under: write ${def.usage}`,
        };
      // the indents: `indent <at>` then `eps <size>`, in the order written
      const indents: { at: number; eps: number }[] = [];
      let open: { at: number; eps: number | null } | null = null;
      const close = () => {
        if (open) {
          if (open.eps === null) return false;
          indents.push({ at: open.at, eps: open.eps });
          open = null;
        }
        return true;
      };
      for (const p of pairs) {
        if (p.key === "indent") {
          if (!close())
            return {
              spec: null,
              message: "contour indented: every indent needs a size: write indent x eps e",
            };
          const at = realOf(p.value, "The indent position");
          if (!at.ok) return { spec: null, message: `contour indented: ${at.message}` };
          open = { at: at.value, eps: null };
        } else if (p.key === "eps") {
          const eps = realOf(p.value, "The indent size");
          if (!eps.ok) return { spec: null, message: `contour indented: ${eps.message}` };
          if (!open || open.eps !== null)
            return {
              spec: null,
              message: "contour indented: eps belongs after an indent: write indent x eps e",
            };
          open.eps = eps.value;
        }
      }
      if (!close())
        return {
          spec: null,
          message: "contour indented: every indent needs a size: write indent x eps e",
        };
      return {
        spec: { kind: "indented_semicircle", radius: nums.radius!, half, side, indents, ...o },
      };
    }
    case "keyhole":
      return {
        spec: {
          kind: "keyhole",
          radius: nums.radius!,
          eps: nums.eps!,
          cut_angle: nums.cut!,
          gap: nums.gap!,
          ...o,
        },
      };
    case "wedge":
      return { spec: { kind: "wedge", radius: nums.radius!, angle: nums.angle!, ...o } };
    case "dogbone":
      return {
        spec: { kind: "dogbone", a: nums.a!, b: nums.b!, eps: nums.eps!, gap: nums.gap!, ...o },
      };
    case "bromwich": {
      const closeWord = get("close")[0]?.value ?? "none";
      if (closeWord !== "none" && closeWord !== "left" && closeWord !== "right")
        return { spec: null, message: "contour bromwich: close is left or right" };
      return {
        spec: {
          kind: "bromwich",
          c: nums.c!,
          height: nums.height!,
          close: closeWord,
          ...(nums.radius !== undefined ? { radius: nums.radius } : {}),
          ...o,
        },
      };
    }
    default:
      return {
        spec: {
          kind: "hankel",
          eps: nums.eps!,
          length: nums.length!,
          cut_angle: nums.cut!,
          ...(nums.gap !== undefined ? { gap: nums.gap } : {}),
          ...o,
        },
      };
  }
}

function contourFromBars(rest: string): ContourRead {
  const m = /^\|\s*(.*?)\s*\|\s*(.*)$/.exec(rest);
  if (!m) return { spec: null, message: CIRCLE_USAGE };
  const centre = centreOf(m[1]!);
  if (!centre.ok) return { spec: null, message: `contour circle: ${centre.message}` };
  let tail = m[2]!.trim();
  const eq = /^=\s*(.*)$/.exec(tail);
  if (!eq || eq[1]!.trim() === "") return { spec: null, message: CIRCLE_USAGE };
  tail = eq[1]!.trim();
  // optional `from a to b` (an arc) and a trailing cw / ccw
  const arc = /^(.*?)\s+from\s+(.*?)\s+to\s+(.*)$/.exec(tail);
  const orient = /^(.*?)\s+(cw|ccw)$/.exec(arc ? "" : tail);
  const radiusText = arc ? arc[1]! : orient ? orient[1]! : tail;
  const r = realOf(radiusText, "The radius");
  if (!r.ok) return { spec: null, message: `contour circle: ${r.message}` };
  if (arc) {
    const a = realOf(arc[2]!, "The start angle");
    if (!a.ok) return { spec: null, message: `contour arc: ${a.message}` };
    const b = realOf(arc[3]!, "The end angle");
    if (!b.ok) return { spec: null, message: `contour arc: ${b.message}` };
    return {
      spec: {
        kind: "arc",
        center: centre.value,
        radius: r.value,
        theta_start: a.value,
        theta_end: b.value,
      },
    };
  }
  return {
    spec: {
      kind: "circle",
      center: centre.value,
      radius: r.value,
      ...(orient && orient[2] === "cw" ? { orientation: "cw" as const } : {}),
    },
  };
}

function splitTop(text: string): string[] {
  const out: string[] = [];
  let depth = 0;
  let cur = "";
  for (const ch of text) {
    if (ch === "(") depth++;
    if (ch === ")") depth--;
    if (ch === "," && depth === 0) {
      out.push(cur);
      cur = "";
    } else cur += ch;
  }
  out.push(cur);
  return out;
}

function contourFromWords(word: string, rest: string): ContourRead {
  switch (word) {
    case "circle":
      return rest.startsWith("|") ? contourFromBars(rest) : { spec: null, message: CIRCLE_USAGE };
    case "arc":
      return rest.startsWith("|")
        ? (() => {
            const read = contourFromBars(rest);
            return read.spec?.kind === "arc"
              ? read
              : {
                  spec: null,
                  message:
                    read.message ??
                    "contour arc needs a radius and two angles: write arc |z - c| = r from a to b",
                };
          })()
        : {
            spec: null,
            message: "contour arc needs a radius and two angles: write arc |z - c| = r from a to b",
          };
    case "rectangle": {
      const parts = splitTop(rest);
      if (parts.length !== 2 || rest.trim() === "")
        return {
          spec: null,
          message: "contour rectangle needs two ranges: write rectangle re_lo..re_hi, im_lo..im_hi",
        };
      let tail = parts[1]!.trim();
      let orientation: Orientation | undefined;
      const o = /^(.*?)\s+(cw|ccw)$/.exec(tail);
      if (o) {
        tail = o[1]!;
        if (o[2] === "cw") orientation = "cw";
      }
      const re = rangeOf(parts[0]!, "the real range");
      if (!re.ok) return { spec: null, message: `contour rectangle: ${re.message}` };
      const im = rangeOf(tail, "the imaginary range");
      if (!im.ok) return { spec: null, message: `contour rectangle: ${im.message}` };
      return {
        spec: {
          kind: "rectangle",
          re_lo: re.value[0],
          re_hi: re.value[1],
          im_lo: im.value[0],
          im_hi: im.value[1],
          ...(orientation ? { orientation } : {}),
        },
      };
    }
    case "polygon": {
      let body = rest.trim();
      let closed = false;
      const c = /^(.*?)\s*\bclosed$/.exec(body);
      if (c) {
        body = c[1]!.replace(/,\s*$/, "");
        closed = true;
      }
      const points: Pt[] = [];
      if (body !== "") {
        for (const part of splitTop(body)) {
          const p = complexOf(part, "The corner");
          if (!p.ok) return { spec: null, message: `contour polygon: ${p.message}` };
          points.push(p.value);
        }
      }
      return { spec: { kind: "polygon", points, closed } };
    }
    default:
      return contourFromKeys(word, rest);
  }
}

function contourFromParametric(rest: string): ContourRead | null {
  const m = /^z\(t\)\s*=\s*(.*?)\s+for\s+t\s+in\s+(.*?)(?:\s+(closed))?$/.exec(rest);
  if (!m) {
    if (/^z\(t\)/.test(rest))
      return {
        spec: null,
        message: "a parametric contour is written z(t) = exp(I*t) for t in 0..2*pi [closed]",
      };
    return null;
  }
  const range = rangeOf(m[2]!, "the range of t");
  if (!range.ok) return { spec: null, message: `contour z(t): ${range.message}` };
  return {
    spec: {
      kind: "parametric",
      z_of_t: m[1]!,
      t_lo: range.value[0],
      t_hi: range.value[1],
      closed: m[3] === "closed",
    },
  };
}

/** The contour written after the word `contour` (or bare): null if it does not look like one. */
function readContour(text: string): ContourRead | null {
  const rest = text.trim();
  if (rest.startsWith("|")) return contourFromBars(rest);
  const para = contourFromParametric(rest);
  if (para) return para;
  const w = /^([A-Za-z]+)\b\s*(.*)$/.exec(rest);
  if (!w) return null;
  if (!KIND_WORDS.includes(w[1]!)) return null;
  return contourFromWords(w[1]!, w[2]!);
}

export function parseText(text: string): TextModel {
  const model: TextModel = {
    expression: null,
    format: "text",
    parameters: {},
    window: null,
    resolution: null,
    branchCuts: {},
    contour: null,
    integrate: false,
    winding: false,
    levels: false,
    residues: [],
    values: [],
    problems: [],
    hasStatements: false,
  };
  const problem = (s: Stmt, message: string) => model.problems.push({ line: s.line + 1, message });
  for (const s of statementsOf(text)) {
    model.hasStatements = true;
    const t = s.text;
    let m: RegExpExecArray | null;
    if ((m = /^f(?:\s*\(\s*z\s*\))?\s*=\s*(.*)$/.exec(t))) {
      const body = m[1]!.trim();
      if (body === "") problem(s, "f needs a formula: write f = 1/(z^2+1)");
      else if (model.expression !== null) problem(s, "f is written twice; keep one line");
      else {
        model.expression = body;
        model.format = body.includes("\\") ? "latex" : "text";
      }
    } else if ((m = /^window\b\s*(.*)$/.exec(t))) {
      const parts = splitTop(m[1]!);
      if (parts.length !== 2 || m[1]!.trim() === "") {
        problem(
          s,
          "window needs two ranges: write window re_lo..re_hi, im_lo..im_hi. You choose the region",
        );
        continue;
      }
      const re = rangeOf(parts[0]!, "the real range");
      if (!re.ok) {
        problem(s, `window: ${re.message}`);
        continue;
      }
      const im = rangeOf(parts[1]!, "the imaginary range");
      if (!im.ok) {
        problem(s, `window: ${im.message}`);
        continue;
      }
      if (!(re.value[0] < re.value[1]) || !(im.value[0] < im.value[1])) {
        problem(s, "window: each lower end must be below its upper end");
        continue;
      }
      model.window = { re: re.value, im: im.value };
    } else if ((m = /^resolution\b\s*(.*)$/.exec(t))) {
      const n = Number(m[1]!.trim());
      if (!Number.isInteger(n) || n < 32 || n > 320)
        problem(s, "resolution is a whole number from 32 to 320");
      else model.resolution = n;
    } else if ((m = /^cut\b\s*(.*)$/.exec(t))) {
      const c = /^(log|sqrt|pow)\s+(.+)$/.exec(m[1]!.trim());
      if (!c) {
        problem(s, "cut needs a function and an angle in radians: write cut log|sqrt|pow 2*pi");
        continue;
      }
      const v = evalReal(c[2]!);
      if (v === null)
        problem(s, `cut ${c[1]}: “${c[2]!.trim()}” is not an angle in radians I can read`);
      else {
        const word = c[2]!.trim();
        model.branchCuts[c[1] as "log" | "sqrt" | "pow"] = NUMBER_TEXT.test(word) ? v : word;
      }
    } else if (/^levels$/.test(t)) model.levels = true;
    else if (/^integrate$/.test(t)) model.integrate = true;
    else if (/^winding$/.test(t)) model.winding = true;
    else if ((m = /^residue\b\s*(.*)$/.exec(t))) {
      const r = /^at\s+(.*?)(?:\s+terms\s+(\S+))?$/.exec(m[1]!.trim());
      if (!r || r[1]!.trim() === "") {
        problem(s, "residue needs a point: write residue at z0 [terms n]");
        continue;
      }
      const p = complexOf(r[1]!, "The point");
      if (!p.ok) {
        problem(s, `residue: ${p.message}`);
        continue;
      }
      let terms: number | undefined;
      if (r[2] !== undefined) {
        const n = Number(r[2]);
        if (!Number.isInteger(n) || n < 0 || n > 6) {
          problem(s, "residue: terms is a whole number from 0 to 6");
          continue;
        }
        terms = n;
      }
      const exactR = literalPoint(r[1]!);
      model.residues.push({
        line: s.line + 1,
        point: p.value,
        ...(exactR ? { exact: exactR } : {}),
        ...(terms !== undefined ? { terms } : {}),
      });
    } else if ((m = /^value\s+at\s+(.+)$/.exec(t))) {
      const p = complexOf(m[1]!, "The point");
      if (!p.ok) {
        problem(s, `value: ${p.message}`);
        continue;
      }
      const exactV = literalPoint(m[1]!);
      model.values.push({ line: s.line + 1, point: p.value, ...(exactV ? { exact: exactV } : {}) });
    } else if ((m = /^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/.exec(t)) && !/^z\(t\)/.test(t)) {
      const value = m[2]!.trim();
      if (!NUMBER_TEXT.test(value))
        problem(s, `${m[1]} = “${value}”: another symbol takes a plain number, such as a = 2`);
      else model.parameters[m[1]!] = value;
    } else {
      const bare = !/^contour\b/.test(t);
      const body = bare ? t : t.replace(/^contour\b\s*/, "");
      const read =
        bare &&
        !/^\||^z\(t\)|^(circle|arc|rectangle|polygon|semicircle|indented|keyhole|wedge|dogbone|bromwich|hankel)\b/.test(
          t,
        )
          ? null
          : readContour(body);
      if (read === null) {
        problem(
          s,
          `“${t.length > 40 ? `${t.slice(0, 40)}…` : t}” is not a statement I read. Statements start with f, window, contour, integrate, winding, residue, value, cut, resolution, levels or a symbol name`,
        );
        continue;
      }
      if (model.contour) {
        problem(s, "there is one contour; keep one contour line");
        continue;
      }
      if (read.message) problem(s, read.message);
      let ready = false;
      let spec = read.spec;
      if (spec && spec.kind !== "polygon" && !specIsValid(spec) && spec.kind !== "parametric") {
        problem(
          s,
          `contour ${spec.kind}: these numbers do not describe a path (a radius must be positive, ends in order)`,
        );
        ready = false;
      } else if (spec)
        ready = specIsSendable(spec) && !(spec.kind === "polygon" && spec.points.length < 2);
      if (spec?.kind === "parametric" && !ready) {
        problem(
          s,
          "contour z(t): write a formula in t and a range with the lower end below the upper end",
        );
        spec = null;
      }
      model.contour = { line: s.line, seg: s.seg, bare, spec, ready };
    }
  }
  return model;
}

/** What is missing, in sentences: the line problems first, then the pieces a request needs. */
export function sentencesOf(model: TextModel): string[] {
  const out = model.problems.map((p) => `Line ${p.line}: ${p.message}.`);
  if (!model.hasStatements) return out;
  if (model.expression === null && model.problems.every((p) => !p.message.startsWith("f "))) {
    out.push("Write the function first: f = 1/(z^2+1) is the form.");
  }
  if (model.expression !== null && model.window === null) {
    out.push(
      "A picture needs a window, and you choose the region: write window re_lo..re_hi, im_lo..im_hi.",
    );
  }
  if ((model.integrate || model.winding) && model.contour === null) {
    out.push(
      `${model.integrate ? "integrate" : "winding"} needs a contour: write contour |z - c| = r, or another contour from the list.`,
    );
  }
  const c = model.contour;
  if (c && c.spec?.kind === "polygon" && !c.ready) {
    const n = c.spec.points.length;
    out.push(
      `The polygon has ${n} corner${n === 1 ? "" : "s"}; it needs at least 2. Write them, or click the picture to add corners.`,
    );
  }
  return out;
}

/* ---------------------------------------------------------------- requests */

export interface PlannedRequest {
  key: string;
  kind: "contour" | "integrate" | "residue" | "value";
  args: ComplexPlaneArgs;
  /** the residue statement this answers */
  residue?: ResidueStatement;
  /** the value statement this answers */
  value?: ValueStatement;
}

export const DEFAULT_RESOLUTION = 160;

function baseOf(model: TextModel): Omit<ComplexPlaneArgs, "action"> | null {
  if (model.expression === null) return null;
  return {
    expression: model.expression,
    variable: "z",
    format: model.format,
    ...(Object.keys(model.parameters).length > 0 ? { parameters: model.parameters } : {}),
    ...(Object.keys(model.branchCuts).length > 0 ? { branch_cuts: model.branchCuts } : {}),
  };
}

/** The requests the text asks for: the picture (a window is needed) and each contour or residue question. */
export function plan(model: TextModel): {
  picture: PlannedRequest | null;
  analyses: PlannedRequest[];
} {
  const base = baseOf(model);
  if (!base) return { picture: null, analyses: [] };
  const mk = (
    kind: PlannedRequest["kind"],
    args: ComplexPlaneArgs,
    residue?: ResidueStatement,
    value?: ValueStatement,
  ): PlannedRequest => ({
    key: JSON.stringify(args),
    kind,
    args,
    ...(residue ? { residue } : {}),
    ...(value ? { value } : {}),
  });
  const picture = model.window
    ? mk("contour", {
        ...base,
        action: "picture",
        window: model.window,
        resolution: model.resolution ?? DEFAULT_RESOLUTION,
      })
    : null;
  const analyses: PlannedRequest[] = [];
  const c = model.contour;
  if (c?.spec && c.ready) {
    if (model.winding)
      analyses.push(mk("contour", { ...base, action: "contour", contour: c.spec }));
    if (model.integrate)
      analyses.push(mk("integrate", { ...base, action: "integrate", contour: c.spec }));
  }
  for (const r of model.residues) {
    analyses.push(
      mk(
        "residue",
        {
          ...base,
          action: "residue",
          point: r.exact ?? r.point,
          ...(r.terms !== undefined ? { laurent_order: r.terms } : {}),
        },
        r,
      ),
    );
  }
  for (const v of model.values) {
    analyses.push(
      mk("value", { ...base, action: "value", point: v.exact ?? v.point }, undefined, v),
    );
  }
  return { picture, analyses };
}

/* -------------------------------------------------------- writing text back */

function fmtCentre(c: Pt): string {
  if (c[0] === 0 && c[1] === 0) return "|z|";
  const neg: Pt = [-c[0], -c[1]];
  if (c[1] === 0 || c[0] === 0) {
    // |z - 1| , |z + 1| , |z - i| , |z + 2i|
    const text = fmtComplex(neg);
    return text.startsWith("-") ? `|z - ${text.slice(1)}|` : `|z + ${text}|`;
  }
  return `|z - (${fmtComplex(c)})|`;
}

const cwWord = (o: Orientation | undefined) => (o === "cw" ? " cw" : "");

/** A contour as the text that reads back to it. Polygons may be written without the word `contour`. */
export function contourToText(spec: ContourSpec, bare = false): string {
  const n = fmtNum;
  const head = bare && spec.kind === "polygon" ? "" : "contour ";
  switch (spec.kind) {
    case "circle":
      return `${head}${fmtCentre(spec.center)} = ${n(spec.radius)}${cwWord(spec.orientation)}`;
    case "arc":
      return `${head}arc ${fmtCentre(spec.center)} = ${n(spec.radius)} from ${n(spec.theta_start)} to ${n(spec.theta_end)}`;
    case "rectangle":
      return `${head}rectangle ${n(spec.re_lo)}..${n(spec.re_hi)}, ${n(spec.im_lo)}..${n(spec.im_hi)}${cwWord(spec.orientation)}`;
    case "polygon":
      return `${head}polygon${spec.points.length > 0 ? " " : ""}${spec.points.map(fmtComplex).join(", ")}${spec.closed ? " closed" : ""}`;
    case "semicircle":
      return `${head}semicircle ${spec.half} center ${n(spec.center_re)} radius ${n(spec.radius)}${cwWord(spec.orientation)}`;
    case "indented_semicircle":
      return `${head}indented ${spec.half} ${spec.side} radius ${n(spec.radius)}${spec.indents
        .map((i) => ` indent ${n(i.at)} eps ${n(i.eps)}`)
        .join("")}${cwWord(spec.orientation)}`;
    case "keyhole":
      return `${head}keyhole radius ${n(spec.radius)} eps ${n(spec.eps)} cut ${n(spec.cut_angle)} gap ${n(spec.gap)}${cwWord(spec.orientation)}`;
    case "wedge":
      return `${head}wedge radius ${n(spec.radius)} angle ${n(spec.angle)}${cwWord(spec.orientation)}`;
    case "dogbone":
      return `${head}dogbone a ${n(spec.a)} b ${n(spec.b)} eps ${n(spec.eps)} gap ${n(spec.gap)}${cwWord(spec.orientation)}`;
    case "bromwich":
      return `${head}bromwich c ${n(spec.c)} height ${n(spec.height)}${
        spec.close !== "none" ? ` close ${spec.close}` : ""
      }${spec.radius != null ? ` radius ${n(spec.radius)}` : ""}${cwWord(spec.orientation)}`;
    case "hankel":
      return `${head}hankel eps ${n(spec.eps)} length ${n(spec.length)} cut ${n(spec.cut_angle)}${
        spec.gap !== undefined ? ` gap ${n(spec.gap)}` : ""
      }${cwWord(spec.orientation)}`;
    case "parametric":
      return `${head}z(t) = ${spec.z_of_t} for t in ${n(spec.t_lo)}..${n(spec.t_hi)}${spec.closed ? " closed" : ""}`;
  }
}

/** A request as the statements that read back to it (the round trip of `plan`). */
export function requestToText(r: ComplexPlaneArgs): string {
  const lines: string[] = [`f = ${r.expression}`];
  for (const [k, v] of Object.entries(r.parameters ?? {})) lines.push(`${k} = ${v}`);
  if (r.window)
    lines.push(
      `window ${fmtNum(r.window.re[0])}..${fmtNum(r.window.re[1])}, ${fmtNum(r.window.im[0])}..${fmtNum(r.window.im[1])}`,
    );
  if (r.resolution !== undefined) lines.push(`resolution ${r.resolution}`);
  for (const [k, v] of Object.entries(r.branch_cuts ?? {})) {
    if (v !== undefined) lines.push(`cut ${k} ${typeof v === "number" ? fmtNum(v) : v}`);
  }
  if (r.contour) lines.push(contourToText(r.contour));
  if (r.action === "integrate") lines.push("integrate");
  if (r.action === "contour") lines.push("winding");
  if (r.action === "residue" && r.point)
    lines.push(
      `residue at ${pointText(r.point)}${r.laurent_order !== undefined ? ` terms ${r.laurent_order}` : ""}`,
    );
  if (r.action === "value" && r.point) lines.push(`value at ${pointText(r.point)}`);
  return lines.join("\n");
}

/* ------------------------------------------------------------ editing text */

function replaceSegment(text: string, line: number, seg: number, replacement: string): string {
  const lines = text.replace(/\r/g, "").split("\n");
  const { segs, comment } = splitLine(lines[line] ?? "");
  const indent = /^\s*/.exec(segs[seg] ?? "")![0];
  segs[seg] = `${seg === 0 ? indent : " "}${replacement}`;
  const body = segs.map((s, k) => (k === 0 ? s : s)).join(";");
  lines[line] = comment ? `${body.trimEnd()} ${comment}` : body;
  return lines.join("\n");
}

/** The text with the contour statement written from `spec` (appended on a new line if there is none). */
export function withContour(text: string, spec: ContourSpec): string {
  const model = parseText(text);
  const c = model.contour;
  if (c) return replaceSegment(text, c.line, c.seg, contourToText(spec, c.bare));
  const base = text.replace(/\s+$/, "");
  return `${base}${base === "" ? "" : "\n"}${contourToText(spec, spec.kind === "polygon")}\n`;
}

/**
 * The text with exactly one `value at` line, at the clicked point rounded to three decimals: a click replaces
 * the earlier one (the first `value at` line is rewritten, any others are left), or appends a line.
 */
export function withValuePoint(text: string, p: Pt): string {
  const at = fmtComplex([Math.round(p[0] * 1000) / 1000 + 0, Math.round(p[1] * 1000) / 1000 + 0]);
  return withPointStatement(text, "value", at);
}

/**
 * A click on a marked point: the point as the engine located it (not rounded to the click). A pole or an
 * essential singularity asks for its residue (f has no value there); any other marker asks for the value.
 */
export function withMarkedPoint(text: string, p: Pt, kind: string): string {
  const exact = (v: number) => Number(v.toPrecision(12)) + 0;
  const at = fmtComplex([exact(p[0]), exact(p[1])]);
  return withPointStatement(
    text,
    kind === "pole" || kind === "essential" ? "residue" : "value",
    at,
  );
}

function withPointStatement(text: string, verb: "value" | "residue", at: string): string {
  const stmt = `${verb} at ${at}`;
  const lines = text.replace(/\r/g, "").split("\n");
  const own = new RegExp(`^\\s*${verb}\\s+at\\s`);
  for (let n = 0; n < lines.length; n++) {
    const { segs } = splitLine(lines[n]!);
    const k = segs.findIndex((x) => own.test(x));
    if (k >= 0) return replaceSegment(text, n, k, stmt);
  }
  const base = text.replace(/\s+$/, "");
  return `${base}${base === "" ? "" : "\n"}${stmt}\n`;
}

/** A polygon statement with one more corner; the line is started if there is no contour yet. */
export function withPolygonPoint(text: string, p: Pt): string {
  const model = parseText(text);
  const spec = model.contour?.spec;
  if (spec && spec.kind === "polygon") {
    if (spec.closed) return text;
    return withContour(text, { ...spec, points: [...spec.points, p] });
  }
  if (model.contour) return text;
  return withContour(text, { kind: "polygon", points: [p], closed: false });
}

export function withPolygonPoints(text: string, pts: Pt[]): string {
  return pts.reduce((t, p) => withPolygonPoint(t, p), text);
}

export function withPolygonClosed(text: string): string {
  const spec = parseText(text).contour?.spec;
  if (!spec || spec.kind !== "polygon" || spec.points.length < 3) return text;
  return withContour(text, { ...spec, closed: true });
}

/** Every number of a spec rounded to `places` decimals: what a drag writes (the expression is untouched). */
export function roundSpec(spec: ContourSpec, places = 4): ContourSpec {
  const f = 10 ** places;
  const r = (v: number) => Math.round(v * f) / f;
  const walk = (v: unknown, key?: string): unknown => {
    if (typeof v === "number") return r(v);
    if (Array.isArray(v)) return v.map((x) => walk(x));
    if (v && typeof v === "object")
      return Object.fromEntries(
        Object.entries(v).map(([k, x]) => [k, k === "z_of_t" ? x : walk(x, k)]),
      );
    return key === undefined ? v : v;
  };
  return walk(spec) as ContourSpec;
}
