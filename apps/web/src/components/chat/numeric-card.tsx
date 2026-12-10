import { CopyMath as Formula } from "@/components/copyable-math";
import type { NumericProvenance, NumericReason, NumericResult } from "@/lib/numeric-types";
import { StatusPill } from "../result-panel";

/** A refusal in plain words, one sentence for each reason the engine can give. */
export const NUMERIC_REASON_TEXT: Record<NumericReason, string> = {
  parse_error: "The expression could not be read.",
  invalid_decay: "These inputs do not describe a supported physical two-body decay.",
  invalid_number: "A value is not an integer, a decimal or a fraction, or it is too large.",
  missing_value: "Every symbol of the expression needs a number.",
  value_violates_assumption: "A value contradicts what was declared about its symbol.",
  undefined_at_values:
    "The expression is not defined at these values (for example a division by zero): there is no number.",
  nothing_to_compute: "The numbers for this computation were not given.",
  dimension_mismatch: "The points do not all have the same number of coordinates.",
  too_few_data: "There are not enough points or rows for this computation.",
  rank_deficient:
    "The predictor columns are linearly dependent, so the least-squares fit is not unique and none is shown.",
  no_sign_change:
    "The function keeps one sign on this bracket. That does not show there is no root: try another bracket.",
  several_roots:
    "The function changes sign more than once in this bracket: choose a bracket around the root you want.",
  invalid_bracket: "The bracket needs its lower end below its upper end.",
  routes_disagree:
    "The exact computation and the independent check did not agree, so no value is shown.",
  resource_limit: "The computation reached a resource limit.",
};

const HEADING: Record<NumericResult["action"], string> = {
  evaluate: "Value at the given numbers",
  two_body_decay: "Two-body decay in the lab frame",
  summary: "Summary of the data",
  distances: "Distances",
  classification: "Precision, recall and F1",
  regression: "Least-squares fit",
  evaluate_rows: "Value for each row",
  root: "Root found numerically in the bracket",
};

/**
 * Exact numbers computed from the user's own numbers: each value exact, with a decimal, shown only if an
 * independent second computation agreed. Worded as a computation on the given numbers, never as an identity.
 * Numbers that appear in none of the user's messages are listed so a made-up number is visible.
 */
export function NumericCard({
  result,
  provenance,
  headingId = "numeric-heading",
}: {
  result: NumericResult;
  provenance?: NumericProvenance;
  headingId?: string;
}) {
  const shown = result.status === "ok";
  const reason = result.reason ? NUMERIC_REASON_TEXT[result.reason] : null;
  const outside = provenance?.not_from_user ?? [];
  const read = Object.entries(result.values_read);

  return (
    <section aria-labelledby={headingId} className="rounded-lg border border-rule bg-raised p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="font-serif text-xl">
          {HEADING[result.action]}
        </h3>
        <StatusPill
          status={result.status}
          okLabel={result.action === "root" ? "Found numerically" : "Computed exactly"}
        />
      </div>

      {outside.length > 0 && (
        <div
          role="note"
          data-testid="not-from-user"
          className="mt-3 rounded-md border border-warn/50 bg-warn-soft/40 px-3 py-2 text-xs"
        >
          <p className="font-medium text-warn">Numbers not found in your messages</p>
          <p className="mt-1 text-muted">{outside.join(", ")}</p>
        </div>
      )}

      {!shown && (
        <div className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn" data-testid="refusal">
          {reason && <p>{reason}</p>}
          {result.message && <p className={reason ? "mt-1 text-xs" : ""}>{result.message}</p>}
          <p className="mt-1 text-xs">No value is shown.</p>
        </div>
      )}

      {result.input_latex && (
        <div className="mt-3 overflow-x-auto text-sm">
          <Formula latex={result.input_latex} />
          {read.length > 0 && (
            <span className="text-muted"> at {read.map(([k, v]) => `${k} = ${v}`).join(", ")}</span>
          )}
        </div>
      )}

      {shown && (
        <table className="mt-3 w-full text-sm" data-testid="values">
          <tbody>
            {result.values.map((v) => (
              <tr key={v.key} className="border-t border-rule align-top">
                <th scope="row" className="py-1.5 pr-3 text-left font-normal text-muted">
                  {v.label}
                </th>
                <td className="min-w-0 py-1.5">
                  {v.undefined ? (
                    <span className="text-muted">{v.undefined}</span>
                  ) : (
                    <span className="overflow-x-auto">
                      <Formula latex={v.exact_latex ?? ""} />
                      {v.decimal && v.decimal !== v.exact_latex && (
                        <span className="text-muted"> ≈ {v.decimal}</span>
                      )}
                      {result.directions?.[v.key] && (
                        <span className="ml-2 text-muted">
                          {result.directions[v.key] === "zero"
                            ? "Zero longitudinal momentum"
                            : `${result.directions[v.key]} in the lab`}
                        </span>
                      )}
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {shown && result.action === "evaluate" && result.sign && (
        <p className="mt-2 text-sm">Checked sign of this value: {result.sign}.</p>
      )}

      {shown && result.assignments.length > 0 && (
        <ul className="mt-3 space-y-0.5 text-sm" data-testid="assignments">
          {result.assignments.map((a) => (
            <li key={a.point}>
              Nearest center of p{a.point}: {a.nearest.map((k) => `c${k}`).join(", ")}
              {a.nearest.length > 1 && " (tie)"}
            </li>
          ))}
        </ul>
      )}

      {shown && !!result.derivation_latex?.length && (
        <details className="mt-3 text-sm">
          <summary className="cursor-pointer">Kinematic relations</summary>
          {result.derivation_latex.map((formula) => (
            <div className="mt-1 overflow-x-auto" key={formula}>
              <Formula latex={formula} />
            </div>
          ))}
        </details>
      )}

      {shown && result.notes.length > 0 && (
        <ul className="mt-3 space-y-0.5 text-xs text-muted">
          {result.notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}

      {shown && result.check && result.action === "root" && (
        <p className="mt-3 text-xs text-muted">
          Found numerically in the bracket you gave, by {result.check.route}. Not an exact value and
          not an identity.
        </p>
      )}

      {shown && result.check && result.action !== "root" && (
        <p className="mt-3 text-xs text-muted">
          Computed exactly from the given numbers; {result.check.agreed} of {result.check.compared}{" "}
          {result.check.compared === 1 ? "value agrees" : "values agree"} with {result.check.route}.
          A fact about these numbers, not an identity.
        </p>
      )}
    </section>
  );
}
