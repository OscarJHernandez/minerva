import type { ComplexPlaneArgs, PlaneWindow } from "./complex-plane-types";

export interface ComplexForm {
  expression: string;
  variable: string;
  format: "latex" | "text";
  /** other symbols' values, "a=2, b=0.5" */
  parameters: string;
  reLo: string;
  reHi: string;
  imLo: string;
  imHi: string;
  resolution: string;
  cutLog: string;
  cutSqrt: string;
  cutPow: string;
}

export const BLANK_COMPLEX_FORM: ComplexForm = {
  expression: "",
  variable: "z",
  format: "text",
  parameters: "",
  reLo: "",
  reHi: "",
  imLo: "",
  imHi: "",
  resolution: "160",
  cutLog: "",
  cutSqrt: "",
  cutPow: "",
};

/** The one-click window the user may press for; nothing is filled in until they do. */
export const SUGGESTED_WINDOW = { reLo: "-3", reHi: "3", imLo: "-3", imHi: "3" };

export type Built<T> = { ok: true; value: T } | { ok: false; error: string };

export function parseParameters(text: string): Built<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const part of text.split(/[,;\n]/)) {
    const t = part.trim();
    if (t === "") continue;
    const m = /^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$/.exec(t);
    if (!m) return { ok: false, error: `Read "${t}" as name=number, for example a=2.` };
    out[m[1]!] = m[2]!;
  }
  return { ok: true, value: out };
}

export function parseWindow(f: ComplexForm): Built<PlaneWindow> {
  const nums = [f.reLo, f.reHi, f.imLo, f.imHi].map((t) => (t.trim() === "" ? NaN : Number(t)));
  if (nums.some((n) => !Number.isFinite(n))) {
    return {
      ok: false,
      error:
        "Give both ends of the real part and of the imaginary part. Minerva does not choose the window.",
    };
  }
  const [a, b, c, d] = nums as [number, number, number, number];
  if (!(a < b) || !(c < d))
    return { ok: false, error: "Each lower end must be below its upper end." };
  return { ok: true, value: { re: [a, b], im: [c, d] } };
}

/** The part of a request every action shares: what f is, and the values the user gave. */
export function buildBase(f: ComplexForm): Built<Omit<ComplexPlaneArgs, "action">> {
  if (f.expression.trim() === "") return { ok: false, error: "Enter the function f(z)." };
  const params = parseParameters(f.parameters);
  if (!params.ok) return params;
  const cuts: NonNullable<ComplexPlaneArgs["branch_cuts"]> = {};
  for (const [key, text] of [
    ["log", f.cutLog],
    ["sqrt", f.cutSqrt],
    ["pow", f.cutPow],
  ] as const) {
    if (text.trim() === "") continue;
    const v = Number(text);
    // a plain number goes as one; an exact angle such as 2*pi or -pi/2 goes as text for the engine to read
    if (Number.isFinite(v)) cuts[key] = v;
    else if (/^[-+*/().\s0-9a-z]+$/i.test(text.trim())) cuts[key] = text.trim();
    else
      return {
        ok: false,
        error: `The ${key} cut angle must be a number of radians, such as 3.14 or 2*pi.`,
      };
  }
  return {
    ok: true,
    value: {
      expression: f.expression.trim(),
      variable: f.variable.trim() || "z",
      format: f.format,
      ...(Object.keys(params.value).length > 0 ? { parameters: params.value } : {}),
      ...(Object.keys(cuts).length > 0 ? { branch_cuts: cuts } : {}),
    },
  };
}

export function buildPicture(f: ComplexForm): Built<ComplexPlaneArgs> {
  const base = buildBase(f);
  if (!base.ok) return base;
  const win = parseWindow(f);
  if (!win.ok) return win;
  const res = Number(f.resolution);
  if (!Number.isInteger(res) || res < 32 || res > 320) {
    return { ok: false, error: "The resolution is a whole number from 32 to 320." };
  }
  return {
    ok: true,
    value: { ...base.value, action: "picture", window: win.value, resolution: res },
  };
}

/** What a request says about f itself (the expression, its syntax and the user's values), without any action. */
export function baseOf(r: ComplexPlaneArgs): Omit<ComplexPlaneArgs, "action"> {
  return {
    expression: r.expression,
    ...(r.variable !== undefined ? { variable: r.variable } : {}),
    ...(r.format !== undefined ? { format: r.format } : {}),
    ...(r.parameters !== undefined ? { parameters: r.parameters } : {}),
    ...(r.branch_cuts !== undefined ? { branch_cuts: r.branch_cuts } : {}),
  };
}
