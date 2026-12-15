/**
 * Turns the plain number strings the Galois engine writes for its Lagrange resolvents (`-540.0`, `23.2379… i`,
 * `-1.88988 - 3.27337 i`, `-1.5e-120`) into LaTeX for display. Pure and closed: anything outside this small
 * notation gives `null` and the card shows the engine's text unchanged, never a guess. Long decimals are cut
 * (never rounded) after `MAX_DIGITS` significant digits and marked with an ellipsis.
 */

const MAX_DIGITS = 12;

const REAL = String.raw`\d+(?:\.\d*)?(?:[eE][+-]?\d+)?`;
const ELLIPSIS = String.raw`(?:…|\.\.\.)?`;
// [sign] real [ellipsis]   then optionally   (+|-) real [ellipsis] i     or just   real [ellipsis] i
const COMPLEX = new RegExp(
  String.raw`^\s*([+-]?)\s*(${REAL})${ELLIPSIS}\s*(i)?\s*(?:([+-])\s*(${REAL})${ELLIPSIS}\s*i)?\s*$`,
);

/** One unsigned decimal, possibly with an exponent, as LaTeX. */
function magnitude(text: string, ellipsis: boolean): string | null {
  const m = /^(\d+)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$/.exec(text);
  if (!m) return null;
  const whole = m[1] ?? "";
  let frac = m[2] ?? "";
  const exp = m[3];
  let cut = ellipsis;
  const room = Math.max(0, MAX_DIGITS - whole.replace(/^0+/, "").length);
  if (frac.length > room && frac.length > 1) {
    frac = frac.slice(0, Math.max(room, 1));
    cut = true;
  }
  // `-540.0` is `-540`: a zero fraction carries no information.
  if (/^0*$/.test(frac) && !cut) frac = "";
  let out = frac ? `${whole}.${frac}` : whole;
  if (cut) out += "\\ldots";
  if (exp !== undefined) {
    const e = String(Number.parseInt(exp, 10));
    out += `\\times 10^{${e}}`;
  }
  return out;
}

/** `23.2379… i` or `-1.88988 - 3.27337 i` as LaTeX with `\mathrm{i}`; `null` when not in that notation. */
export function complexNumberLatex(text: string): string | null {
  const m = COMPLEX.exec(text);
  if (!m) return null;
  const [, sign1, first, lone, sign2, second] = m;
  const ell = /…|\.\.\./;
  // Which of the pieces carried an ellipsis: find them in order in the source.
  const marks = [...text.matchAll(new RegExp(`${REAL}\\s*(${ell.source})?`, "g"))].map(
    (x) => !!x[1],
  );
  const neg = sign1 === "-" ? "-" : "";
  const a = magnitude(first ?? "", marks[0] ?? false);
  if (a === null) return null;
  if (second === undefined) {
    return lone ? `${neg}${a}\\,\\mathrm{i}` : `${neg}${a}`;
  }
  if (lone) return null; // `3 i + 4 i` is not a number the engine writes
  const b = magnitude(second, marks[1] ?? false);
  if (b === null) return null;
  return `${neg}${a} ${sign2 === "-" ? "-" : "+"} ${b}\\,\\mathrm{i}`;
}

/** `ℓ_{k}^{p} = power` for a tower step's Lagrange resolvent; `null` when the power is not readable. */
export function lagrangeLatex(k: number, prime: number, power: string): string | null {
  if (!Number.isInteger(k) || !Number.isInteger(prime) || k < 0 || prime < 0) return null;
  const value = complexNumberLatex(power);
  if (value === null) return null;
  return `\\ell_{${k}}^{${prime}} = ${value}`;
}
