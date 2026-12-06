import { CopyMath as Formula } from "@/components/copyable-math";
import type { RecurrenceChecks, RecurrenceReport } from "@/lib/chat-types";
import { Restrictions, StatusPill } from "../result-panel";

function how(checks: RecurrenceChecks): string {
  const v = checks.iteration;
  const agreed = v ? `${v.numeric_points_agreed} of ${v.numeric_points_checked}` : "no";
  const method =
    checks.method === "boundary_system"
      ? "solving the recurrence with your conditions as a linear system, then iterating on"
      : checks.method === "family_iteration"
        ? "iterating the recurrence from the formula's first values, with sampled constants"
        : "iterating the recurrence from your conditions";
  return `Checked by ${method} at ${checks.samples} parameter sample${checks.samples === 1 ? "" : "s"}: ${agreed} values agreed to 40 digits.`;
}

/**
 * A linear recurrence with constant coefficients. The closed form is the card's single result; a family's
 * constants are arbitrary because conditions were missing, and a special case is the recurrence on a relation
 * where the main form does not apply, checked on its own. Conditions and relations are the user's.
 */
export function RecurrenceCard({ report }: { report: RecurrenceReport }) {
  const ok = report.status === "ok" && report.result_latex;
  const proved = report.verification?.symbolic_zero === true;
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label="Recurrence">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">Recurrence</h3>
        <StatusPill
          status={report.status}
          okLabel={proved ? "Solved, proved and checked" : "Solved and checked"}
        />
      </div>
      {report.recurrence_latex && (
        <div className="mt-2 text-sm text-muted">
          Read as <Formula latex={report.recurrence_latex} />
          {report.conditions_latex.length > 0 && (
            <>
              {" "}
              with your conditions{" "}
              {report.conditions_latex.map((c, i) => (
                <span key={c}>
                  {i > 0 && ", "}
                  <Formula latex={c} />
                </span>
              ))}
            </>
          )}
          .
        </div>
      )}
      {report.given_latex.length > 0 && (
        <p className="mt-1 text-sm text-muted" aria-label="Your relations">
          Holds given your relations{" "}
          {report.given_latex.map((g, i) => (
            <span key={g}>
              {i > 0 && ", "}
              <Formula latex={g} />
            </span>
          ))}{" "}
          (substituted, not checked).
        </p>
      )}
      <p className="text-sm text-muted">{report.message}</p>

      {ok && (
        <>
          <div className="mt-4">
            <h4 className="text-sm font-medium">
              {report.kind === "family" ? "General solution (a family)" : "Solution"}
            </h4>
            <Formula latex={report.result_latex ?? ""} display />
            {report.kind === "family" && (
              <p className="text-xs text-muted">
                {report.constants.map((c, i) => (
                  <span key={c}>
                    {i > 0 && ", "}
                    <Formula latex={c} />
                  </span>
                ))}{" "}
                are arbitrary constants: give {report.order - report.conditions_latex.length} more
                condition
                {report.order - report.conditions_latex.length === 1 ? "" : "s"} to fix them.
              </p>
            )}
            <Restrictions
              latex={report.restrictions_latex}
              complete={report.restrictions_complete}
            />
          </div>

          {report.special_cases.length > 0 && (
            <div className="mt-4" aria-label="Special cases">
              <h4 className="text-sm font-medium">Where the formula does not apply</h4>
              {report.special_cases.map((c) => (
                <div key={c.relation_latex} className="mt-2">
                  <p className="text-sm">
                    When <Formula latex={c.relation_latex} />:
                  </p>
                  {c.status === "ok" && c.result_latex ? (
                    <>
                      <Formula latex={c.result_latex} display />
                      <p className="text-xs text-muted">{how(c.checks)}</p>
                    </>
                  ) : (
                    <p className="text-xs text-muted">Not solved: {c.message}</p>
                  )}
                </div>
              ))}
            </div>
          )}

          <div className="mt-4 text-xs text-muted" aria-label="How it was checked">
            <p>{how(report.checks)}</p>
            {report.roots_latex.length > 0 && (
              <p className="mt-1">
                Characteristic roots:{" "}
                {report.roots_latex.map((r, i) => (
                  <span key={`${r}-${i}`}>
                    {i > 0 && ", "}
                    <Formula latex={r} />
                  </span>
                ))}
                .
              </p>
            )}
            <p className="mt-1">
              Substituted back into the recurrence
              {report.conditions_latex.length > 0 ? " and the conditions" : ""}:{" "}
              {proved ? "simplifies to 0 (a proof)" : "not shown to simplify to 0"}.
            </p>
            <p className="mt-1">{report.convention}</p>
          </div>
        </>
      )}
    </section>
  );
}
