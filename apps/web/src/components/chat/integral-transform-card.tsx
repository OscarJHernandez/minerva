import { CopyMath as Math } from "@/components/copyable-math";
import type { IntegralTransformReport } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

const TITLE: Record<NonNullable<IntegralTransformReport["action"]>, string> = {
  abel_forward: "Abel transform",
  abel_invert: "Abel inversion",
  fractional_integral: "Fractional integral",
  fractional_derivative: "Fractional derivative",
  laplace: "Laplace transform",
  inverse_laplace: "Inverse Laplace transform",
  convolution: "Convolution",
};

const REASON: Record<string, string> = {
  order_missing: "The order is yours to give; none was given.",
  order_not_numeric: "The order must be a number.",
  order_out_of_range: "The order is outside the supported range.",
  lower_missing: "The lower terminal is yours to give; none was given.",
  lower_unreadable: "The lower terminal could not be read.",
  lower_not_real: "The lower terminal must be a real number.",
  fractional_kind_missing:
    "Riemann–Liouville or Caputo is your choice; none was given, and the two differ.",
  second_missing: "A second function is needed.",
  resource_limit: "The computation ran out of time or size.",
};

/**
 * Abel, fractional, Laplace and convolution results. A result is shown only if it agrees with the defining integral
 * evaluated numerically (evidence, not a proof). With a candidate of the user's the card gives only a verdict and
 * the points where it disagrees: the correct result is never shown.
 */
export function IntegralTransformCard({ report }: { report: IntegralTransformReport }) {
  const title = report.action ? TITLE[report.action] : "Integral transform";
  const candidate = report.verdict !== null;
  const v = report.verification;
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label={title}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">{title}</h3>
        <StatusPill
          status={report.status}
          okLabel={candidate ? "Your result checked numerically" : "Checked numerically"}
        />
      </div>
      {report.input_latex && (
        <div className="mt-2 text-sm text-muted">
          <Math latex={report.input_latex} />
        </div>
      )}
      {report.status === "ok" && !candidate && report.result_latex && (
        <div className="mt-3" data-testid="transform-result">
          <Math latex={report.result_latex} display />
          <p className="text-xs text-muted">
            Agrees with the defining integral at sampled points: numerical evidence, not a proof.
          </p>
        </div>
      )}
      {candidate && (
        <p className="mt-3 text-sm" data-testid="candidate-verdict">
          {report.verdict === "agrees"
            ? "Your result agrees with the defining integral at every sampled point (evidence, not a proof)."
            : report.verdict === "disagrees"
              ? "Your result does not agree with the defining integral. The correct result is not shown here."
              : "Your result could not be decided; that does not show it is right or wrong."}
        </p>
      )}
      {report.disagreements.length > 0 && (
        <ul className="mt-2 list-disc pl-5 text-xs text-muted" data-testid="disagreements">
          {report.disagreements.map((d) => (
            <li key={d.point}>
              at {d.point}: relative difference {d.relative_difference}
            </li>
          ))}
        </ul>
      )}
      {report.status !== "ok" && (
        <p className="mt-3 text-sm text-muted">
          {report.reason ? (REASON[report.reason] ?? report.message) : report.message}
        </p>
      )}
      {report.conditions_latex.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs text-muted" aria-label="Conditions">
          {report.conditions_latex.map((c) => (
            <li key={c}>
              <Math latex={c} />
            </li>
          ))}
        </ul>
      )}
      {v && (
        <p className="mt-3 text-xs text-muted" data-testid="transform-check">
          Checked at {v.numeric_points} points ({v.points_agreed} agreed
          {v.parameter_sets > 0 ? `, ${v.parameter_sets} parameter set(s)` : ""}); largest relative
          difference {v.max_rel_error ?? "n/a"} against a tolerance of {v.tolerance}. Symbolic leg:{" "}
          {v.symbolic_zero === null ? "not run" : v.symbolic_zero ? "zero" : "not zero"}.
        </p>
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
