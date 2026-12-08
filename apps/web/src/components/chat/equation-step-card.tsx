import { CopyMath as Math } from "@/components/copyable-math";
import type { EquationStepReport } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

type Verdict = NonNullable<EquationStepReport["verdict"]>;

const VERDICT: Record<Verdict, { label: string; tone: string }> = {
  equivalent: { label: "Same solutions on the domain", tone: "bg-ok-soft text-ok" },
  forward_only: { label: "Extra solutions can appear", tone: "bg-warn-soft text-warn" },
  backward_only: { label: "A solution was lost", tone: "bg-warn-soft text-warn" },
  neither: { label: "The solutions differ both ways", tone: "bg-warn-soft text-warn" },
  conditional: { label: "Valid only for some parameter values", tone: "bg-warn-soft text-warn" },
  domain_missing: { label: "Domain needed", tone: "bg-warn-soft text-warn" },
  not_verified: { label: "Not decided", tone: "bg-warn-soft text-warn" },
  unsupported: { label: "Not supported", tone: "bg-warn-soft text-warn" },
};

const REASON: Record<string, string> = {
  squared_both_sides: "Squaring both sides",
  divided_by_possibly_zero: "Dividing by an expression that can be zero",
  multiplied_by_possibly_zero: "Multiplying by an expression that can be zero",
  cancelled_common_factor: "Cancelling a common factor",
  domain_changed: "The two equations are defined on different sets",
  branch_restriction: "A root or sign condition restricts one branch",
  noninvertible_substitution: "A substitution that is not shown to be invertible",
  multiplicity_changed: "A root changes multiplicity",
  parameter_degenerate: "A parameter value breaks the step",
  other: "The solution sets differ",
};

/**
 * The verdict on a step between two of the user's equations. This compares solution sets, not whether two expressions
 * are equal. The domain is the user's. A solution value is shown only when the user asked for it (`witness`); without
 * it the card says that a solution of one equation is not a solution of the other, never which.
 */
export function EquationStepCard({ report }: { report: EquationStepReport }) {
  const verdict = report.verdict ? VERDICT[report.verdict] : null;
  const w = report.witness;
  return (
    <section
      className="rounded-lg border border-rule bg-raised p-5"
      aria-label="Equation step check"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">Is the step valid?</h3>
        {verdict ? (
          <span
            className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-medium ${verdict.tone}`}
          >
            {verdict.label}
          </span>
        ) : (
          <StatusPill status={report.status} />
        )}
      </div>
      {report.before_latex && report.after_latex && (
        <div data-testid="equation-step-equations">
          <Math latex={report.before_latex} display />
          <Math latex={report.after_latex} display />
        </div>
      )}
      {report.domain && (
        <p className="mt-1 text-sm" data-testid="equation-step-domain">
          <span className="font-medium">Domain:</span>{" "}
          {report.domain.kind === "interval" && report.domain.interval_latex ? (
            <Math latex={`${report.domain.variable} \\in ${report.domain.interval_latex}`} />
          ) : report.domain.kind === "real" ? (
            "real numbers"
          ) : (
            "complex numbers"
          )}{" "}
          <span className="text-muted">(stated by you)</span>
        </p>
      )}
      <p className="mt-2 text-sm text-muted">{report.message}</p>
      {report.reason && report.verdict !== "equivalent" && (
        <p className="mt-2 text-sm" data-testid="equation-step-reason">
          <span className="font-medium">Reason:</span> {REASON[report.reason] ?? report.reason}
          {report.offending_latex && (
            <>
              {" "}
              (<Math latex={report.offending_latex} />)
            </>
          )}
          .
        </p>
      )}
      {report.parameter_cases.length > 0 && (
        <ul className="mt-2 space-y-1 text-sm" data-testid="equation-step-cases">
          {report.parameter_cases.map((c) => (
            <li key={c.condition_latex}>
              <Math latex={c.condition_latex} />:{" "}
              {VERDICT[c.verdict as Verdict]?.label ?? c.verdict}
            </li>
          ))}
        </ul>
      )}
      {report.incomplete && (
        <p className="mt-2 text-sm text-warn" data-testid="equation-step-incomplete">
          Check incomplete: cut short, so nothing is claimed either way.
        </p>
      )}
      {w && (w.lost || w.introduced) ? (
        <div
          className="mt-3 rounded border border-rule p-3 text-sm"
          data-testid="equation-step-witness"
        >
          {w.lost && (
            <p>
              A solution of the first equation that is not a solution of the second:{" "}
              <Math latex={`${report.domain?.variable ?? "x"} = ${w.lost}`} />
            </p>
          )}
          {w.introduced && (
            <p>
              A solution of the second equation that does not solve the first:{" "}
              <Math latex={`${report.domain?.variable ?? "x"} = ${w.introduced}`} />
            </p>
          )}
        </div>
      ) : (
        (report.solution_lost || report.solution_introduced) && (
          <p className="mt-2 text-sm text-muted" data-testid="equation-step-withheld">
            {report.solution_lost &&
              "A solution of the first equation is not a solution of the second. "}
            {report.solution_introduced &&
              "A solution of the second equation does not solve the first. "}
            Ask to see it if you want the value.
          </p>
        )
      )}
    </section>
  );
}
