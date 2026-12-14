"use client";

import { Math as Tex } from "@minerva/ui/math";
import { StatusPill } from "@/components/result-panel";
import { complexLatex, formatComplex, formatNumber } from "@/lib/complex-plane";
import type { ComplexPlaneResult, ComplexPoint } from "@/lib/complex-plane-types";

/** A refusal in plain words; an unknown reason falls back to the engine's own message. */
export const COMPLEX_REASON_TEXT: Record<string, string> = {
  window_missing:
    "A picture needs the region to draw. Give the real and imaginary ends of the window; Minerva does not choose it.",
  window_invalid: "The window must be two finite intervals with the lower end below the upper end.",
  not_numeric: "A picture needs numbers: every symbol other than z must have a value. Give them.",
  parse_error: "The expression could not be read, or the input is incomplete.",
  contour_through_pole:
    "The contour passes through a pole of f, so the integral does not exist along this path. Move the contour.",
  crosses_branch_cut:
    "The contour crosses a branch cut, so f is not continuous along it. Choose a contour that avoids the cut, or a keyhole or Hankel contour around it.",
  not_closed:
    "The residue route needs a closed contour. The quadrature along the open path is a measurement of that path only.",
  essential_singularity_inside:
    "An essential singularity lies inside the contour; the residue route needs a verified Laurent series there.",
  routes_disagree:
    "The quadrature and the residue sum disagree, so no value is shown. This usually means a pole is missing from the list or lies on the path.",
  quadrature_unreliable: "The numerical integral did not converge reliably, so no value is shown.",
  not_analytic:
    "f is not analytic (it uses conjugates, absolute values or parts), so there are no residues or contour integrals to find.",
  multivalued_function:
    "This function is multivalued in a way the contour tools do not handle. Use log, sqrt or a power with a branch cut you choose.",
  point_missing: "Pick a point first.",
  point_invalid: "The point must be a finite complex number.",
  value_undefined: "f has no value at this point (a pole, a branch point or a point on a cut).",
  branch_cut_invalid: "A branch cut direction must be a number of radians.",
  too_close: "The contour passes too close to a singular point for the integral to be reliable.",
  singularities_unresolved:
    "Some singular points inside could not be located, so the residue route is not available.",
  residue_unverified: "A residue could not be checked independently, so it is not shown.",
  verification_failed: "The result did not pass its independent checks, so none is shown.",
  contour_missing: "Choose a contour first.",
  contour_invalid:
    "The numbers of this contour do not describe a path (a radius or ordering is off).",
  unsupported: "Minerva does not support this case.",
  resource_limit: "The computation reached a resource limit.",
};

const FLAG_TEXT: Record<string, string> = {
  passes_through_pole: "passes through a pole",
  crosses_cut: "crosses a branch cut",
  too_close: "passes very close to a singular point",
};

function describePoint(points: ComplexPoint[], index: number | null | undefined): string {
  if (index == null) return "";
  const p = points[index];
  return p ? ` (${p.kind.replace("_", " ")} at ${formatComplex(p.re, p.im, 3)})` : "";
}

/**
 * The value of f at a point the user asked for (a click or a `value at` line), as one sentence. It is a number
 * evaluated at two precisions: not a proof, not an equation, so it has no number and no handle.
 */
export function ValueLine({
  at,
  label,
  result,
}: {
  at: [number, number] | null;
  /** the point as the user or the request wrote it, shown instead of a rounded number */
  label?: string;
  result: ComplexPlaneResult | null;
}) {
  const where =
    label ??
    (at
      ? formatComplex(at[0], at[1], 10)
      : result?.value_at
        ? formatComplex(result.value_at[0], result.value_at[1], 10)
        : "the point");
  if (!result)
    return (
      <p className="text-sm text-muted" data-testid="value-line" role="status">
        f({where}): asking the engine…
      </p>
    );
  if (result.status !== "ok" || result.value_re == null || result.value_im == null)
    return (
      <p className="text-sm text-warn" data-testid="value-line">
        f({where}) has no value shown.{" "}
        {(result.reason ? COMPLEX_REASON_TEXT[result.reason] : null) ?? result.message ?? ""}
      </p>
    );
  const [lo, hi] = result.value_digits ?? [30, 60];
  return (
    <p className="text-sm" data-testid="value-line">
      <span className="font-mono">
        f({where}) ≈ {result.value_latex ?? formatComplex(result.value_re, result.value_im, 12)}
      </span>
      <span className="text-muted">
        {" "}
        (evaluated numerically; {lo} and {hi} digits agree
        {result.value_modulus != null ? `; |f| = ${formatNumber(result.value_modulus, 6)}` : ""}
        {result.value_argument != null
          ? `, arg f = ${(result.value_argument / Math.PI).toFixed(4)}π`
          : ""}
        )
      </span>
    </p>
  );
}

export function ComplexRefusal({ result }: { result: ComplexPlaneResult }) {
  const text = result.reason ? COMPLEX_REASON_TEXT[result.reason] : null;
  return (
    <div className="rounded bg-warn-soft p-3 text-sm text-warn" data-testid="refusal">
      {text && <p>{text}</p>}
      {result.message && <p className={text ? "mt-1 text-xs" : ""}>{result.message}</p>}
      {!text && !result.message && <p>No result.</p>}
    </div>
  );
}

/**
 * What the engine said about a contour or a point, in words: the quadrature, the residue sum with each
 * residue, whether the two routes agree, flags, the measured tails of an infinite contour and notes.
 * Nothing here is a proof: "agree" means two independent numerical routes gave the same number.
 */
export function ComplexResults({
  result,
  points,
  hideNotes,
}: {
  result: ComplexPlaneResult;
  points: ComplexPoint[];
  /** notes the picture already shows under the figure: not repeated here */
  hideNotes?: string[];
}) {
  const q = result.quadrature;
  const rs = result.residue_sum;
  const value = integralValue(result);
  // the evidence box says what the "two routes agree" notes say
  const notes = [...new Set(result.notes ?? [])].filter(
    (n) =>
      !(hideNotes ?? []).includes(n) &&
      !n.startsWith("two routes agree:") &&
      !n.startsWith("numerical estimate: two quadrature rules agree"),
  );
  return (
    <div className="space-y-3" data-testid="complex-results">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <StatusPill status={result.status} okLabel={statusLabel(result)} />
      </div>
      {result.status !== "ok" && <ComplexRefusal result={result} />}

      {(result.flags ?? []).length > 0 && (
        <ul className="space-y-1 text-sm text-warn" data-testid="flags">
          {result.flags!.map((f, k) => (
            <li key={k}>
              The contour {FLAG_TEXT[f.kind] ?? f.kind}
              {describePoint(points, f.point_index)}.{f.message ? ` ${f.message}` : ""}
            </li>
          ))}
        </ul>
      )}

      {result.status === "ok" && (result.winding ?? []).length > 0 && (
        <div data-testid="winding-list" className="space-y-1">
          <h4 className="text-sm font-medium">Winding numbers</h4>
          <ul className="space-y-0.5 text-sm">
            {result.winding!.map((w) => (
              <li key={w.point_index}>
                About{" "}
                {windingPointText(result.points?.length ? result.points : points, w.point_index)}:{" "}
                <span className="font-mono">{w.n}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.action === "integrate" && result.status === "ok" && value && (
        <div data-testid="result-latex" className="space-y-1">
          <h4 className="text-sm font-medium">Value</h4>
          <Tex latex={`\\oint f\\,dz = ${value}`} display />
        </div>
      )}

      {result.agree != null && (
        <p
          data-testid="agree"
          className={`rounded px-3 py-2 text-sm ${result.agree ? "bg-ok-soft text-ok" : "bg-bad-soft text-bad"}`}
        >
          {result.agree ? agreeText(result) : disagreeText(result)}
        </p>
      )}

      {(q || rs) && (
        <div data-testid="routes" className="space-y-2">
          <h4 className="text-sm font-medium">How it was checked</h4>
          {q && (
            <div data-testid="quadrature">
              <p className="text-sm">
                {result.evidence === "numerical_estimate"
                  ? "Quadrature along the contour: "
                  : "Route 1, quadrature along the contour: "}
                <span className="font-mono">{formatComplex(q.value_re, q.value_im, 10)}</span>{" "}
                <span className="text-muted">± {formatNumber(q.error_estimate, 2)}</span>
              </p>
              <p className="text-xs text-muted">
                Quadrature of f(z(t)) z′(t), piece by piece. The error is the integrator&apos;s own
                estimate, a measurement and not a bound.
              </p>
            </div>
          )}
          {rs && (
            <div data-testid="residue-sum">
              <p className="text-sm">
                Route 2, residues: 2πi · Σ n·Res ={" "}
                <span className="font-mono">{formatComplex(rs.value_re, rs.value_im, 10)}</span>
              </p>
              {rs.terms.length === 0 ? (
                <p className="text-sm text-muted">No listed point has a nonzero winding number.</p>
              ) : (
                <ul className="space-y-1 text-sm">
                  {rs.terms.map((t) => (
                    <li key={t.point_index} data-testid="residue-term">
                      <Tex
                        latex={`\\operatorname{Res}_{z=${pointLatex(points, t.point_index)}} f = ${t.residue_latex}`}
                      />
                      <span className="text-muted">
                        {" "}
                        ≈ {formatComplex(t.residue_re, t.residue_im, 6)}, winding {t.n}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      )}

      {result.status === "ok" && result.order != null && (
        <div data-testid="residue-result" className="space-y-1 text-sm">
          <p>
            {result.order === "essential"
              ? "An essential singularity: there is no pole order."
              : result.order === "regular"
                ? "f is regular here: the residue is 0."
                : `A pole of order ${result.order}.`}
          </p>
          {result.residue_latex && (
            <Tex latex={`\\operatorname{Res} f = ${result.residue_latex}`} display />
          )}
          {result.residue_re != null && result.residue_im != null && (
            <p className="font-mono">{formatComplex(result.residue_re, result.residue_im, 10)}</p>
          )}
          {(result.laurent ?? []).length > 0 && (
            <ul data-testid="laurent" className="text-muted">
              {result.laurent!.map((t) => (
                <li key={t.power}>
                  <Tex latex={`c_{${t.power}} = ${t.coefficient_latex}`} />
                </li>
              ))}
            </ul>
          )}
          {result.check && (
            <p className="text-xs text-muted" data-testid="residue-check">
              Small-circle check:{" "}
              {result.check.agree
                ? "the integral over a small circle divided by 2πi agrees with this residue"
                : "the small-circle integral does not agree"}
              {result.check.error != null
                ? ` (difference ${formatNumber(result.check.error, 2)})`
                : ""}
              .
            </p>
          )}
        </div>
      )}

      {result.truncation && result.truncation.measured_tail.length > 0 && (
        <div data-testid="truncation">
          <h4 className="text-sm font-medium">Truncation of the infinite contour</h4>
          <p className="text-xs text-muted">
            Measured at growing radii: how much the part beyond each radius contributes. A
            measurement, not a bound.
          </p>
          <table className="mt-1 text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="pr-4 font-normal">Radius</th>
                <th className="font-normal">Measured tail</th>
              </tr>
            </thead>
            <tbody>
              {result.truncation.measured_tail.map((t, k) => (
                <tr key={k}>
                  <td className="pr-4 font-mono">{formatNumber(t.radius, 4)}</td>
                  <td className="font-mono">{formatNumber(t.value, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {notes.length > 0 && (
        <ul className="list-disc pl-5 text-xs text-muted" data-testid="notes">
          {notes.map((n, k) => (
            <li key={k}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** The one displayed value of an integral: SymPy's exact form when the routes agreed on one, else the checked number. */
function integralValue(result: ComplexPlaneResult): string | null {
  if (result.status !== "ok" || !result.agree) return null;
  if (result.result_latex) return result.result_latex;
  const rs = result.residue_sum;
  if (rs) return complexLatex(rs.value_re, rs.value_im);
  const q = result.quadrature;
  return q ? complexLatex(q.value_re, q.value_im) : null;
}

/** What "agree" means depends on the evidence: never claim a residue route that was not run. */
function agreeText(result: ComplexPlaneResult): string {
  if (result.evidence === "numerical_estimate")
    return "Numerical estimate: two quadrature rules (tanh-sinh and Gauss-Legendre) agree. No residue route applies to this contour and function, so there is no second, independent method; this is a measurement, not a proof.";
  return "Two routes agree: the quadrature along the contour and the sum of residues gave the same value. This is a numerical check, not a proof.";
}

function disagreeText(result: ComplexPlaneResult): string {
  return result.evidence === "numerical_estimate"
    ? "The two quadrature rules do not agree, so no value is stated."
    : "The quadrature and the residue sum do not agree, so no value is stated.";
}

/** The point a winding number is about, in words: its kind and where it is. */
function windingPointText(points: ComplexPoint[], index: number): string {
  const p = points[index];
  if (!p) return `point ${index + 1}`;
  const kind = p.kind === "given" ? "the point" : `the ${p.kind.replace("_", " ")}`;
  return `${kind} ${formatComplex(p.re, p.im, 4)}`;
}

function pointLatex(points: ComplexPoint[], index: number): string {
  const p = points[index];
  if (!p) return `p_{${index + 1}}`;
  return p.latex && p.latex.trim() !== ""
    ? p.latex
    : `${formatNumber(p.re, 4)}${p.im < 0 ? "-" : "+"}${formatNumber(Math.abs(p.im), 4)}i`;
}

function statusLabel(result: ComplexPlaneResult): string {
  switch (result.action) {
    case "picture":
      return "Drawn from samples";
    case "contour":
      return "Contour checked";
    case "integrate":
      return result.agree
        ? result.evidence === "numerical_estimate"
          ? "Numerical estimate"
          : "Two routes agree"
        : "Integral computed";
    case "residue":
      return "Residue found";
    case "value":
      return "Evaluated numerically";
    default:
      return "Done";
  }
}
