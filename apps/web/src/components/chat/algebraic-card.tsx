import { CopyMath as Math } from "@/components/copyable-math";
import type { AlgebraicReport } from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

function coefficientKind(c: AlgebraicReport["product_coefficients"][number]): string {
  if (c.integer) return "integer";
  return c.rational ? "rational" : "irrational";
}

/**
 * The minimal polynomial of an exact algebraic number, or the expanded product of (x - a). Everything shown
 * passed the engine's checks; the vanishing of a polynomial at the number is numerical evidence (120 digits).
 */
export function AlgebraicCard({ report }: { report: AlgebraicReport }) {
  const product = report.action === "product";
  const check = report.check;
  return (
    <section
      className="rounded-lg border border-rule bg-raised p-5"
      aria-label={product ? "Expanded product" : "Minimal polynomial"}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">
          {product ? "Expanded product" : "Minimal polynomial"}
        </h3>
        <StatusPill status={report.status} okLabel="Checked to 120 digits" />
      </div>
      {report.inputs_latex.length > 0 && (
        <div className="mt-2 text-sm text-muted">
          {product ? "Numbers a: " : "Number: "}
          {report.inputs_latex.map((t, i) => (
            <span key={i} className="mr-3">
              <Math latex={t} />
            </span>
          ))}
        </div>
      )}
      <p className="mt-2 text-sm text-muted">{report.message}</p>

      {!product && report.polynomial_latex && (
        <div className="mt-3">
          <Math latex={report.polynomial_latex} display />
          {report.monic_latex && report.monic_latex !== report.polynomial_latex && (
            <p className="text-sm text-muted">
              Monic form: <Math latex={report.monic_latex} />
            </p>
          )}
          <p className="text-xs text-muted">
            Degree {report.degree}; integer coefficients with no common factor.
          </p>
        </div>
      )}
      {!product && check && (
        <ul className="mt-2 list-disc pl-5 text-xs text-muted">
          <li>
            Vanishes at the number to 60 and 120 digits:{" "}
            {check.vanishes_at_60 && check.vanishes_at_120 ? "yes" : "no"} (numerical evidence, not
            a proof)
          </li>
          <li>
            Irreducible over the rationals (independent factorisation):{" "}
            {check.irreducible === null ? "not run" : check.irreducible ? "yes" : "no"}
          </li>
          <li>
            Second algorithm:{" "}
            {check.second_algorithm === "agrees"
              ? "agrees"
              : check.second_algorithm === "differs"
                ? "differs"
                : "could not run"}
          </li>
        </ul>
      )}

      {product && report.product_coefficients.length > 0 && (
        <div className="mt-3">
          {report.product_latex && <Math latex={report.product_latex} display />}
          <table className="mt-2 w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="pr-3 font-medium">Power</th>
                <th className="pr-3 font-medium">Kind</th>
                <th className="pr-3 font-medium">Value</th>
                <th className="font-medium">Minimal polynomial (in y)</th>
              </tr>
            </thead>
            <tbody>
              {report.product_coefficients.map((c) => (
                <tr key={c.power} className="border-t border-rule align-top">
                  <td className="pr-3">
                    <Math latex={`x^{${c.power}}`} />
                  </td>
                  <td className="pr-3">{coefficientKind(c)}</td>
                  <td className="pr-3">
                    {c.latex && c.rational ? <Math latex={c.latex} /> : <span>{c.value}</span>}
                  </td>
                  <td>
                    <Math latex={c.minimal_polynomial_latex} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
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
