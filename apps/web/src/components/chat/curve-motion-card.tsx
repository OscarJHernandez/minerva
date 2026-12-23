import { CopyMath as Math } from "@/components/copyable-math";
import type { CurveMotionReport } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

const TITLE: Record<NonNullable<CurveMotionReport["action"]>, string> = {
  arc_length: "Arc length",
  time_integral: "Descent time: the integral",
  time: "Travel time",
  isochrony: "Isochrony",
  compare: "Comparing curves",
};

const VERDICT: Record<NonNullable<CurveMotionReport["verdict"]>, string> = {
  consistent_with_isochrony:
    "Consistent with isochrony on these starts: the times agree. This is evidence on these starts, not a proof.",
  not_isochronous: "Not isochronous: the times differ between these starts.",
  undecided: "Undecided: the checked times do not settle it.",
  fastest_of_these_candidates:
    "The fastest of these candidates only. Nothing is said about curves not listed, and no curve is called optimal.",
  equal_within_the_check:
    "The leading times are equal to the accuracy of the check: none of these candidates is shown to be faster.",
};

const REASON: Record<string, string> = {
  value_missing: "A value is yours to give (potential, start or end) and was not given.",
  input_incomplete: "The input is incomplete.",
  curve_incomplete: "The curve is incomplete.",
  unreadable_input: "The input could not be read.",
  unsupported_form: "This form is not supported.",
  too_many_coordinates: "More coordinates than supported.",
  start_is_equilibrium: "The start is an equilibrium: the bead would never move.",
  energy_not_sufficient: "The energy does not allow reaching the end.",
};

/**
 * Arc length and descent time along a curve the user gives. Times are numbers shown only when two independent legs
 * agree; the time integral is only formulated, isochrony is evidence on sampled starts, and a comparison covers
 * the listed candidates alone.
 */
export function CurveMotionCard({ report }: { report: CurveMotionReport }) {
  const title = report.action ? TITLE[report.action] : "Curve motion";
  const value = report.value_latex ?? report.result_latex;
  // the label about assumed values has its own place on every card
  const notes = (report.notes ?? []).filter((n) => !/^(Assumed|Chosen) by the assistant/.test(n));
  const formulation = report.action === "time_integral";
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label={title}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">{title}</h3>
        <StatusPill
          status={report.status}
          okLabel={formulation ? "Formulated, not evaluated" : "Checked numerically"}
        />
      </div>
      {report.metric_note && <p className="mt-2 text-xs text-muted">{report.metric_note}</p>}
      {report.status === "ok" && formulation && (report.representation_latex ?? value) && (
        <div className="mt-3" data-testid="formulation">
          <Math latex={(report.representation_latex ?? value) as string} display />
          <p className="text-xs text-muted">
            This is the integral that gives the time. It is formulated, not evaluated.
          </p>
        </div>
      )}
      {report.status === "ok" && !formulation && value && report.result_kind !== "verdict" && (
        <div className="mt-3" data-testid="curve-value">
          <Math latex={value} display />
          {report.result_kind === "numeric" && (
            <p className="text-xs text-muted">
              A number checked by two independent legs, for this curve only.
            </p>
          )}
        </div>
      )}
      {report.times.length > 0 && (
        <table className="mt-3 w-full text-sm" aria-label="Times">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="pr-3">Curve or start</th>
              <th className="pr-3">Start</th>
              <th>Time</th>
            </tr>
          </thead>
          <tbody>
            {report.times.map((t, i) => (
              <tr key={`${t.label}-${t.start}-${i}`}>
                <td className="pr-3">{t.label || "-"}</td>
                <td className="pr-3">{t.start}</td>
                <td>
                  {t.value}
                  {t.verified ? "" : " (not verified)"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {report.verdict && (
        <p className="mt-3 text-sm" data-testid="curve-verdict">
          {VERDICT[report.verdict]}
          {report.spread_relative !== null && report.action === "isochrony"
            ? ` Relative spread of the times: ${report.spread_relative.toExponential(2)}.`
            : ""}
        </p>
      )}
      {report.status !== "ok" && (
        <p className="mt-3 text-sm text-muted">
          {[report.reason && REASON[report.reason], report.message].filter(Boolean).join(" ")}
        </p>
      )}
      {notes.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-xs text-muted" aria-label="How the input was read">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
      {report.conditions.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-xs text-muted">
          {report.conditions.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      )}
      {report.checks.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs text-muted" aria-label="Checks">
          {report.checks.map((c) => (
            <li key={c.name}>
              <span className="font-medium">{c.name}:</span>{" "}
              {c.passed === null ? "not run" : c.passed ? "agreed" : "did not agree"}
              {c.relative_difference !== null
                ? ` (relative difference ${c.relative_difference.toExponential(1)})`
                : ""}
              {c.detail ? ` — ${c.detail}` : ""}
            </li>
          ))}
        </ul>
      )}
      {report.symbolic_leg && (
        <p className="mt-2 text-xs text-muted">
          Symbolic leg:{" "}
          {report.symbolic_leg === "zero"
            ? "zero"
            : report.symbolic_leg === "not_run"
              ? "not run"
              : "not decided"}
          .
        </p>
      )}
    </section>
  );
}
