import { CertifiedLine } from "./certified-line";
import { CopyMath as Math } from "@/components/copyable-math";
import type { InequalityReport } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

const VERDICT: Record<NonNullable<InequalityReport["verdict"]>, { label: string; tone: string }> = {
  proved: { label: "True on the domain: proved", tone: "bg-ok-soft text-ok" },
  counterexample: { label: "Fails: counterexample", tone: "bg-warn-soft text-warn" },
  numerically_supported: {
    label: "No violation found: evidence, not a proof",
    tone: "bg-ok-soft text-ok",
  },
  holds_on_all: { label: "True on every listed assignment: exact", tone: "bg-ok-soft text-ok" },
  fails_on_assignment: { label: "False on a listed assignment", tone: "bg-warn-soft text-warn" },
};

const SOURCE: Record<InequalityReport["domain"][number]["source"], string> = {
  stated: "stated",
  assumption: "from the stated sign",
  stated_and_assumption: "stated, with the stated sign",
};

/**
 * The verdict on one stated inequality and the domain it was judged on. The domain is the user's: every row says
 * where it came from. A proof names its method; a counterexample is an exact point inside the domain; a sample
 * without a proof is worded as evidence.
 */
export function InequalityCard({ report }: { report: InequalityReport }) {
  const verdict = report.verdict ? VERDICT[report.verdict] : null;
  const cx = report.counterexample;
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label="Inequality check">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">Is the inequality true?</h3>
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
      {report.lhs_latex && report.rhs_latex && report.relation && (
        <Math latex={`${report.lhs_latex} ${report.relation} ${report.rhs_latex}`} display />
      )}
      {report.domain.length > 0 && (
        <ul className="mt-1 space-y-1 text-sm" data-testid="inequality-domain">
          {report.domain.map((d) => (
            <li key={d.variable}>
              <Math latex={`${d.variable} \\in ${d.interval_latex}`} />{" "}
              <span className="text-muted">({SOURCE[d.source]})</span>
            </li>
          ))}
        </ul>
      )}
      {report.enumeration && (
        <p className="mt-2 text-sm" data-testid="inequality-enumeration">
          {report.enumeration.statement}: {report.enumeration.assignments_checked} of{" "}
          {report.enumeration.assignments_total} assignments, exact substitution, no sampling.
        </p>
      )}
      <p className="mt-2 text-sm text-muted">{report.message}</p>
      {report.verdict === "proved" && report.method_text && (
        <p className="mt-2 text-sm" data-testid="inequality-method">
          <span className="font-medium">Method:</span> {report.method_text}.
        </p>
      )}
      {report.verdict === "numerically_supported" && (
        <p className="mt-2 text-sm text-muted" data-testid="inequality-sample">
          {report.points_probed} points probed ({report.probes.join(", ")})
          {report.points_skipped > 0
            ? `; ${report.points_skipped} skipped where the expression is undefined or not real (not counterexamples)`
            : ""}
          .
        </p>
      )}
      {report.incomplete && (
        <p className="mt-2 text-sm text-warn" data-testid="inequality-incomplete">
          Check incomplete: the probes were cut short, so nothing is claimed either way.
        </p>
      )}
      {cx && (
        <div
          className="mt-3 rounded border border-rule p-3 text-sm"
          data-testid="inequality-witness"
        >
          <div className="font-medium">
            {cx.kind === "equal"
              ? "A point where both sides are equal (the inequality is strict)"
              : "A point where the inequality fails"}
          </div>
          <ul className="mt-1 space-y-1">
            {Object.entries(cx.substitution).map(([name, value]) => (
              <li key={name}>
                <Math latex={`${name} = ${value}`} />
              </li>
            ))}
          </ul>
          <p className="mt-1">
            <span className="text-muted">left side</span> <Math latex={cx.lhs_value} />{" "}
            <span className="text-muted">right side</span> <Math latex={cx.rhs_value} />{" "}
            <span className="text-muted">left minus right</span> <Math latex={cx.difference} />
          </p>
          <p className="mt-1 text-xs text-muted">
            {cx.probe === "enumeration"
              ? "An exact assignment of the listed values; nothing is claimed for other values."
              : `An exact point inside the domain, checked at 60 and 120 digits (a ${cx.probe} probe).`}
          </p>
          <CertifiedLine certified={cx.certified} />
        </div>
      )}
    </section>
  );
}
