/**
 * Turns the plain strings the group engine writes (`D_4`, `r^2`, `s r^3`, `(1 2 3)(4 5)`, `C_2 x C_2`, `x*y`)
 * into LaTeX for display. Pure and closed: a string with a character outside the known notation gives `null`
 * and the caller shows it as text, never a guess.
 */

const SUPERSCRIPT: Record<string, string> = {
  "0": "⁰",
  "1": "¹",
  "2": "²",
  "3": "³",
  "4": "⁴",
  "5": "⁵",
  "6": "⁶",
  "7": "⁷",
  "8": "⁸",
  "9": "⁹",
  "-": "⁻",
};
const SUBSCRIPT: Record<string, string> = {
  "0": "₀",
  "1": "₁",
  "2": "₂",
  "3": "₃",
  "4": "₄",
  "5": "₅",
  "6": "₆",
  "7": "₇",
  "8": "₈",
  "9": "₉",
};

/** One token of the notation, longest alternatives first. */
const TOKEN =
  /\s+|\(\d+(?: \d+)*\)|[A-Za-z]+_\{?[A-Za-z0-9]+\}?|[A-Za-z]+\^\{?-?[A-Za-z0-9]+\}?|[A-Za-z]+|\d+|\^\{?-?[A-Za-z0-9]+\}?|[*,|]|[/]/y;

function atom(tok: string): string | null {
  let m = /^([A-Za-z]+)_\{?([A-Za-z0-9]+)\}?$/.exec(tok);
  if (m) return `${name(m[1] ?? "")}_{${m[2]}}`;
  m = /^([A-Za-z]+)\^\{?(-?[A-Za-z0-9]+)\}?$/.exec(tok);
  if (m) return `${name(m[1] ?? "")}^{${m[2]}}`;
  m = /^\^\{?(-?[A-Za-z0-9]+)\}?$/.exec(tok);
  if (m) return `^{${m[1]}}`;
  if (/^\(\d+(?: \d+)*\)$/.test(tok)) return tok.replace(/ /g, "\;");
  if (/^\d+$/.test(tok)) return tok;
  if (/^[A-Za-z]+$/.test(tok)) return name(tok);
  if (tok === "*") return "\\cdot ";
  if (tok === ",") return ",";
  if (tok === "|") return "|";
  if (tok === "/") return "/";
  return null;
}

/** A single letter is a symbol; a longer word (`trivial`, `order`) is text. */
function name(word: string): string {
  return word.length === 1 ? word : `\\mathrm{${word}}`;
}

/** LaTeX for a group name or element label, or null when it is not in the known notation. */
export function groupLatex(text: string): string | null {
  const s = text.trim();
  if (s === "") return null;
  const out: string[] = [];
  let pos = 0;
  let pendingSpace = false;
  const words = [...s.matchAll(/\S+/g)].map((m) => m[0]);
  // a standalone `x` between two other tokens is the direct product
  const isProduct = (i: number): boolean =>
    words[i] === "x" && i > 0 && i < words.length - 1 && /[A-Za-z0-9)}]$/.test(words[i - 1] ?? "");
  let wi = -1;
  while (pos < s.length) {
    TOKEN.lastIndex = pos;
    const m = TOKEN.exec(s);
    if (!m) return null;
    const tok = m[0];
    pos += tok.length;
    if (/^\s+$/.test(tok)) {
      pendingSpace = true;
      continue;
    }
    // locate the whitespace-separated word this token starts, to decide on `x`
    if (tok === "x") {
      wi = words.indexOf("x", wi + 1);
      if (isProduct(wi)) {
        out.push("\\times ");
        pendingSpace = false;
        continue;
      }
    }
    const a = atom(tok);
    if (a === null) return null;
    if (pendingSpace && out.length > 0 && !a.startsWith("^") && !out[out.length - 1]?.endsWith(" "))
      out.push("\\,");
    pendingSpace = false;
    out.push(a);
  }
  return out.join("");
}

/** Plain-text exponents and indices as Unicode (for SVG text, which cannot hold formulas): `r^2` becomes `r²`. */
export function groupUnicode(text: string): string {
  return text
    .replace(/\^\{?(-?\d+)\}?/g, (_, e: string) => [...e].map((c) => SUPERSCRIPT[c] ?? c).join(""))
    .replace(/_\{?(\d+)\}?/g, (_, e: string) => [...e].map((c) => SUBSCRIPT[c] ?? c).join(""));
}

export type ProseSegment =
  { kind: "text"; text: string } | { kind: "math"; latex: string } | { kind: "code"; text: string };

/** Group notation inside a sentence: `D_4`, `C_2 x C_2`, `n_3`, `r^2`, `s r^k` (only after a backtick). */
const INLINE =
  /[A-Za-z]_\{?[A-Za-z0-9]+\}?(?: x [A-Za-z]_\{?[A-Za-z0-9]+\}?)*|\b[a-z]\^\{?(?:-?\d+|[a-z])\}?/g;

/**
 * Splits a sentence of the engine's messages into text, formulas and code. Backtick spans are never shown with
 * their backticks: a span in group notation becomes a formula, anything else (`x mod k`, `a -> b`) inline code.
 */
export function proseSegments(text: string): ProseSegment[] {
  const out: ProseSegment[] = [];
  const pushText = (chunk: string) => {
    let last = 0;
    for (const m of chunk.matchAll(INLINE)) {
      const latex = groupLatex(m[0]);
      if (latex === null) continue;
      const at = m.index ?? 0;
      if (at > last) out.push({ kind: "text", text: chunk.slice(last, at) });
      out.push({ kind: "math", latex });
      last = at + m[0].length;
    }
    if (last < chunk.length) out.push({ kind: "text", text: chunk.slice(last) });
  };
  const parts = text.split("`");
  parts.forEach((part, i) => {
    if (i % 2 === 1 && i < parts.length - 1) {
      const latex = groupLatex(part);
      if (latex !== null && /[\^_]/.test(part)) out.push({ kind: "math", latex });
      else out.push({ kind: "code", text: part });
    } else if (part !== "") {
      // an unpaired trailing backtick is dropped, never shown
      pushText(part);
    }
  });
  return out;
}
