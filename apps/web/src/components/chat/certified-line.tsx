import type { CertifiedEnclosure } from "@/lib/chat-types";

/** "certified at x = ...: lhs - rhs in [mid +/- rad]": an interval enclosure at that exact point, never a proof. */
export function certifiedText(c: CertifiedEnclosure): string | null {
  if (c.status !== "certified" || c.scope !== "point" || c.midpoint == null || c.radius == null) {
    return null;
  }
  const where = Object.entries(c.point)
    .map(([name, value]) => `${name} = ${value}`)
    .join(", ");
  const value = c.midpoint_imag != null ? `${c.midpoint} + ${c.midpoint_imag} i` : c.midpoint;
  const what = c.quantity === "lhs - rhs" ? "lhs \u2212 rhs" : "value";
  return `${c.wording}${where ? ` at ${where}` : ""}: ${what} \u2208 [${value} \u00b1 ${c.radius}]`;
}

export function CertifiedLine({ certified }: { certified?: CertifiedEnclosure | null }) {
  const text = certified ? certifiedText(certified) : null;
  if (!text) return null;
  return (
    <p className="mt-1 text-xs text-muted" data-testid="certified-enclosure">
      {text}. An interval enclosure at this exact point only, not a proof for any domain.
    </p>
  );
}
