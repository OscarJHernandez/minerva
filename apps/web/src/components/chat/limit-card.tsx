import { CopyMath as Math } from "@/components/copyable-math";
import type { LimitCheck, LimitReport, LimitSide } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

const SIDE_LABEL: Record<LimitSide["side"], string> = {
  right: "From the right",
  left: "From the left",
  infinity: "Along the variable",
};

const REASON: Record<string, string> = {
  no_candidate: "No single value was found: the values may oscillate or approach different values.",
  numeric_disagrees: "A candidate was proposed and the numerical check did not confirm it.",
  convergence_not_established:
    "The numerical check could not establish a limit: it is too slow or irregular.",
  one_side_unverified: "One side was verified and the other was not.",
  one_sided_limits_differ: "Both one-sided limits were verified and they differ.",
  sum_form_not_supported: "This sum is not a Riemann sum of the supported shape.",
  point_unreadable: "The point is not a finite real number, ∞ or −∞.",
  unsupported_form: "This form is not supported.",
  resource_limit: "The computation ran out of time or size.",
};

function measurement(check: LimitCheck): string {
  const digits = `precisions ${check.precisions.join(" and ")} digits`;
  if (check.method === "partial_sums") {
    const first = check.sizes[0];
    const last = check.sizes[check.sizes.length - 1];
    const sizes = first !== undefined && last !== undefined ? `N = ${first} to ${last}` : "";
    const sets = check.parameter_sets > 0 ? `${check.parameter_sets} parameter set(s); ` : "";
    return `Partial sums at ${sizes}, extrapolated${check.extrapolated ? ` to ${check.extrapolated}` : ""}; uncertainty ${check.closest_error ?? "n/a"} (a measurement, not a bound); ${sets}${digits}.`;
  }
  if (check.sequence_summary) return `${check.sequence_summary}. Checked at ${digits}.`;
  if (check.kind === "finite") {
    const rate = check.rate ? `error shrinks like distance^${check.rate}; ` : "";
    return `${rate}error at the closest scale ${check.closest_error ?? "n/a"} (${check.closest_scale ?? "n/a"}); ${digits}.`;
  }
  return `values grow monotonically at every scale and the growth does not slow; ${check.closest_error ?? "n/a"} at ${check.closest_scale ?? "n/a"}; ${digits}.`;
}

function arrow(report: LimitReport): string | null {
  if (!report.variable || !report.point_latex) return null;
  const side = report.direction === "+" ? "^{+}" : report.direction === "-" ? "^{-}" : "";
  return `\\lim_{${report.variable} \\to ${report.point_latex}${side}}`;
}

/**
 * The limit of an expression at a point or of a Riemann sum. A value is shown only if an independent numerical
 * check of the original expression agreed; it is always "checked numerically", never proved, and a rate or error
 * is a measurement. The user's claimed value is quoted, and whether it matches is the engine's verdict.
 */
export function LimitCard({ report }: { report: LimitReport }) {
  const ok = report.status === "ok" && report.limit_latex !== null;
  const doesNotExist = report.existence === "does_not_exist";
  const lead = arrow(report);
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label="Limit">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">Limit</h3>
        <StatusPill status={report.status} okLabel="Checked numerically" />
      </div>
      {report.input_latex && (
        <div className="mt-2 text-sm text-muted">
          {lead && <Math latex={lead} />} <Math latex={report.input_latex} />
        </div>
      )}
      {ok && report.limit_latex && (
        <div className="mt-3" data-testid="limit-value">
          <Math latex={report.limit_latex} display />
          <p className="text-xs text-muted">
            {report.kind === "plus_infinity"
              ? "Tends to +∞."
              : report.kind === "minus_infinity"
                ? "Tends to −∞."
                : "A finite limit."}{" "}
            Numerical evidence, not a proof.
          </p>
        </div>
      )}
      {doesNotExist && (
        <p className="mt-3 text-sm" data-testid="does-not-exist">
          The two-sided limit does not exist: the limit from the right and the limit from the left
          were each verified numerically, and they differ.
        </p>
      )}
      {!ok && !doesNotExist && (
        <p className="mt-3 text-sm text-muted">
          {report.reason ? (REASON[report.reason] ?? report.message) : report.message}
        </p>
      )}
      {report.claim_verdict && report.claimed_latex && (
        <p className="mt-3 text-sm" data-testid="claim">
          Your value <Math latex={report.claimed_latex} />:{" "}
          {report.claim_verdict === "confirmed"
            ? "confirmed by the same numerical check."
            : report.claim_verdict === "differs"
              ? report.limit_latex
                ? "does not match the verified limit."
                : "does not match the verified one-sided limits."
              : "not confirmed (no value was verified); that does not show it is wrong."}
        </p>
      )}
      {report.sides.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs text-muted">
          {report.sides.map((s) => (
            <li key={s.side}>
              <span className="font-medium">{SIDE_LABEL[s.side]}:</span>{" "}
              {s.status === "ok" && s.limit_latex ? (
                <>
                  <Math latex={s.limit_latex} />
                  {s.check ? ` — ${measurement(s.check)}` : ""}
                </>
              ) : (
                <>not verified{s.reason ? ` (${REASON[s.reason] ?? s.reason})` : ""}</>
              )}
            </li>
          ))}
        </ul>
      )}
      {report.notes.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-xs text-muted">
          {report.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
