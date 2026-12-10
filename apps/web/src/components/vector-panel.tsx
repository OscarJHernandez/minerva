"use client";

import { Math } from "@minerva/ui/math";
import { useId } from "react";
import type { VectorRequest, VectorResult } from "@/lib/types";
import { Numbered } from "./chat/equation-number";
import { StatusPill } from "./result-panel";
import { SingularSection } from "./vector-singular";

/**
 * Vector calculus: what was read, the result by component along the unit vectors, where the
 * coordinates break down and how the result was checked. A result is drawn only when the engine
 * verified it; numerical agreement is labelled as such, never as a proof.
 */
export function VectorPanel({
  result,
  request,
}: {
  result: VectorResult;
  request?: VectorRequest;
}) {
  const headingId = useId();
  const shown = result.status === "ok";
  const v = result.verification;
  const label =
    result.derivation === "radial_weak_form"
      ? result.evidence === "conditional"
        ? "Conditional weak derivation"
        : "Derived from radial Green’s identity"
      : v?.method === "inverse_power_weak_pairings"
        ? "Checked by exact test-function pairings"
        : result.singular?.proof_status === "derived"
          ? "Derived, and confirmed by independent pairings"
          : result.evidence === "conditional"
            ? "Holds given the premises you supplied"
            : result.evidence === "identity" && result.steps.length > 0
              ? "Each step checked"
              : v
                ? v.symbolic_zero === true
                  ? "Proved by a symbolic zero test, and numerically checked"
                  : "Numerically checked; no symbolic proof"
                : "Verified";
  return (
    <section
      aria-labelledby={headingId}
      className="rounded-lg border border-rule bg-raised p-5"
      data-testid="vector-panel"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id={headingId} className="font-serif text-xl">
          Vector calculus
        </h2>
        <StatusPill status={result.status} okLabel={label} />
      </div>

      <p className="mt-1 text-xs text-muted">
        {result.action === "convert" && result.to
          ? `Converted from ${request?.coordinates ?? "the given"} to ${result.coordinates} coordinates`
          : `${result.coordinates[0]?.toUpperCase() ?? ""}${result.coordinates.slice(1)} coordinates`}
      </p>

      {result.input_latex && (
        <div className="mt-3">
          <div className="text-xs uppercase tracking-wide text-muted">Input as read</div>
          <div className="overflow-x-auto">
            <Math latex={result.input_latex} display label="Input" />
          </div>
        </div>
      )}

      {shown &&
        result.intermediates?.map((row) => (
          <div key={row.input_latex} className="mt-3 text-sm">
            <div className="text-xs uppercase tracking-wide text-muted">
              Intermediate cross product
            </div>
            <div className="overflow-x-auto">
              <Math
                latex={`${row.input_latex} = ${row.result_latex}`}
                display
                label="Intermediate result"
              />
            </div>
            <p className="text-xs text-muted">Checked numerically at {row.points_agreed} points.</p>
            {row.restrictions_latex.map((condition) => (
              <div key={condition} className="overflow-x-auto">
                <Math latex={condition} label="Condition" />
              </div>
            ))}
            {!row.restrictions_complete && (
              <p className="text-xs text-muted">Additional restrictions may apply.</p>
            )}
          </div>
        ))}

      {shown && result.result_kind === "matrix" && result.result_latex && (
        <div className="mt-3 space-y-2">
          <div className="text-xs uppercase tracking-wide text-muted">
            Jacobian ∂(x, y, z)/∂(q₁, q₂, q₃)
          </div>
          <div className="overflow-x-auto">
            <Math latex={result.result_latex} display label="Jacobian" />
          </div>
          {result.determinant_latex && (
            <div className="overflow-x-auto">
              <Math latex={`\\det J = ${result.determinant_latex}`} display label="Determinant" />
            </div>
          )}
          {result.scale_factors_latex.length > 0 && (
            <div className="overflow-x-auto">
              <Math
                latex={`h = (${result.scale_factors_latex.join(",\\ ")})`}
                label="Scale factors"
              />
            </div>
          )}
        </div>
      )}

      {shown && result.singular && <SingularSection result={result} singular={result.singular} />}

      {shown && result.singular_hint === "point_source" && (
        <p
          role="note"
          className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn"
          data-testid="singular-hint"
        >
          This is the classical value, valid away from the source only. The full divergence includes
          a delta term at the point source. Use the distributional action to derive it.
        </p>
      )}

      {shown &&
        !result.integral &&
        !result.singular &&
        result.result_kind === "scalar" &&
        result.result_latex && (
          <div className="mt-3">
            <div className="text-xs uppercase tracking-wide text-muted">Result</div>
            <div className="overflow-x-auto">
              <Numbered k="result">
                <Math latex={result.result_latex} display className="text-xl" label="Result" />
              </Numbered>
            </div>
          </div>
        )}

      {shown && result.result_kind === "vector" && (
        <div className="mt-3">
          <div className="text-xs uppercase tracking-wide text-muted">
            Result, by component along the unit vectors
          </div>
          <ul className="mt-1 space-y-1" data-testid="components">
            {result.components_latex.map((c, i) => (
              <li key={result.basis_latex[i] ?? i} className="min-w-0 overflow-x-auto">
                <Numbered k={`component:${i}`}>
                  <Math latex={`${result.basis_latex[i] ?? ""}:\\quad ${c}`} label="Component" />
                </Numbered>
              </li>
            ))}
          </ul>
        </div>
      )}

      {shown && result.steps.length > 0 && (
        <div className="mt-3" data-testid="steps">
          <div className="text-xs uppercase tracking-wide text-muted">Steps</div>
          <ol className="mt-1 space-y-3">
            {result.steps.map((step, i) => (
              <li
                key={`${i}-${step.title}`}
                className="rounded border border-rule bg-sunk p-3"
                data-testid={`step-${i}`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-sm font-medium">
                    {i + 1}. {step.title}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs ${
                      step.evidence === "conditional"
                        ? "bg-warn-soft text-warn"
                        : "bg-ok-soft text-ok"
                    }`}
                  >
                    {step.evidence === "conditional" ? "Conditional" : "Identity"}
                  </span>
                </div>
                {step.part_latex && (
                  <div className="mt-1 overflow-x-auto text-sm">
                    <span className="text-xs text-muted">Part </span>
                    <Math latex={step.part_latex} label="Part" />
                  </div>
                )}
                <div className="overflow-x-auto">
                  <Numbered k={`step:${i}`}>
                    <Math latex={step.after_latex} display label={`Step ${i + 1} result`} />
                  </Numbered>
                </div>
                {step.needs.length > 0 && (
                  <p className="text-xs text-muted">
                    Needs {step.needs.join(", ")} fields (declared by you).
                  </p>
                )}
                {step.given.length > 0 && (
                  <p className="text-xs text-warn">Given: {step.given.join("; ")}</p>
                )}
              </li>
            ))}
          </ol>
        </div>
      )}

      {shown && result.integral && (
        <div className="mt-3" data-testid="integral">
          <div className="text-xs uppercase tracking-wide text-muted">
            {result.integral.theorem ? `${result.integral.theorem}: the two sides` : "Integral"}
          </div>
          <ul className="mt-1 space-y-2">
            {result.integral.values.map((v) => (
              <li key={v.label} className="min-w-0 overflow-x-auto">
                <Math
                  latex={`${v.label} = ${v.latex ?? v.numeric ?? ""}`}
                  display
                  label="Integral"
                />
                <p className="text-xs text-muted">
                  {v.exact
                    ? "Exact value, checked against an independent quadrature."
                    : "Numerical approximation: no closed form was found."}
                  {v.numeric && v.exact ? ` ≈ ${v.numeric}` : ""}
                </p>
              </li>
            ))}
          </ul>
          <p className="mt-1 text-xs text-muted" data-testid="orientation">
            Orientation: {result.integral.orientation}
          </p>
          {result.integral.method === "numerical" && (
            <p role="note" className="mt-2 rounded bg-warn-soft p-2 text-sm text-warn">
              This is a numerical approximation, not an exact value.
            </p>
          )}
          {result.integral.hypotheses.length > 0 && (
            <div className="mt-2" data-testid="hypotheses">
              <div className="text-xs uppercase tracking-wide text-muted">Hypotheses</div>
              <ul className="mt-1 space-y-1 text-sm">
                {result.integral.hypotheses.map((h) => (
                  <li key={h.text}>
                    <span className="font-medium">{h.status}</span>: {h.text}{" "}
                    <span className="text-muted">({h.note})</span>
                  </li>
                ))}
              </ul>
              <p className="mt-1 text-xs text-muted">
                “checked” is a finite scan of the domain, never a proof of smoothness.
              </p>
            </div>
          )}
        </div>
      )}

      {shown && result.em && (
        <div className="mt-3" data-testid="em-computation">
          <div className="text-xs uppercase tracking-wide text-muted">{result.em.method}</div>
          <ul className="mt-1 space-y-2">
            {result.em.items.map((item) => (
              <li key={item.label} className="min-w-0 overflow-x-auto">
                <div className="text-sm font-medium">{item.label}</div>
                {item.latex ? (
                  <Math latex={item.latex} display label={item.label} />
                ) : (
                  <p className="font-mono text-sm">{item.numeric}</p>
                )}
                {item.note && <p className="text-xs text-muted">{item.note}</p>}
              </li>
            ))}
          </ul>
          {result.em.checks.map((c) => (
            <p key={c} className="mt-1 text-xs text-muted">
              {c}
            </p>
          ))}
          {result.em.approximate && (
            <p role="note" className="mt-2 rounded bg-warn-soft p-2 text-sm text-warn">
              Numerical approximation agreeing with an independent method; not an exact value.
            </p>
          )}
          {result.em.holds === false && (
            <p role="note" className="mt-2 rounded bg-warn-soft p-2 text-sm text-warn">
              The candidate does not satisfy every requirement.
            </p>
          )}
        </div>
      )}

      {shown && (result.equations_latex?.length ?? 0) > 0 && (
        <div className="mt-3" data-testid="equations">
          <div className="text-xs uppercase tracking-wide text-muted">Derived equation</div>
          {result.equations_latex?.map((eq) => (
            <div key={eq} className="overflow-x-auto">
              <Math latex={eq} display label="Derived equation" />
            </div>
          ))}
        </div>
      )}

      {result.given.length > 0 && (
        <p
          role="note"
          className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn"
          data-testid="given"
        >
          This holds only given {result.given.join("; ")}. You supplied{" "}
          {result.given.length === 1 ? "it" : "them"}: Minerva does not check that{" "}
          {result.given.length === 1 ? "it is" : "they are"} true, so the result is not an identity.
        </p>
      )}

      {result.applicable.length > 0 && (
        <div className="mt-3" data-testid="applicable">
          <div className="text-xs uppercase tracking-wide text-muted">
            Identities that match (none applied)
          </div>
          <ul className="mt-1 space-y-2">
            {result.applicable.map((a, i) => (
              <li
                key={`${a.rule_id}-${a.path.join(".")}-${i}`}
                className={`rounded border border-rule p-2 ${a.blocked ? "opacity-70" : ""}`}
              >
                <div className="text-sm font-medium">
                  {a.rule_id}
                  {a.reverse ? " (right to left)" : ""}
                  {a.path.length > 0 ? ` at part ${a.path.join(".")}` : ""}
                </div>
                <div className="overflow-x-auto">
                  <Math latex={`${a.part_latex} \\;\\to\\; ${a.result_latex}`} label="Rewrite" />
                </div>
                {a.blocked && <p className="text-xs text-warn">Blocked: {a.note}</p>}
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.search_complete === false && result.steps.length > 0 && (
        <p className="mt-2 text-xs text-muted">
          The search stopped at its bounds, so this chain may not be the shortest.
        </p>
      )}

      {result.blocked.length > 0 && (
        <div role="note" className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn">
          {result.blocked.map((b) => (
            <p key={`${b.needs}-${b.fields.join()}`}>
              Not shown: it needs{" "}
              {b.needs === "c2" ? "twice continuously differentiable" : "smooth"}{" "}
              {b.fields.join(", ")}. {b.note}.
            </p>
          ))}
          <p className="mt-1 text-xs">
            Minerva does not assume smoothness. If the field is that smooth, declare it and ask
            again.
          </p>
        </div>
      )}

      {(result.needs_premises?.length ?? 0) > 0 && (
        <div
          role="note"
          className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn"
          data-testid="needs"
        >
          <p>
            This derivation needs these field equations as premises, and they were not supplied:
          </p>
          <ul className="mt-1 list-disc pl-5">
            {result.needs_premises?.map((n) => (
              <li key={n}>
                <code>{n}</code>
              </li>
            ))}
          </ul>
          <p className="mt-1 text-xs">They are yours to adopt: Minerva does not assume them.</p>
        </div>
      )}

      {result.undeclared.length > 0 && (
        <p role="note" className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn">
          Not declared: {result.undeclared.join(", ")}. Declare each as a field or a constant; an
          undeclared symbol is never treated as a constant.
        </p>
      )}

      {result.message &&
        (!shown ||
          result.derivation === "radial_weak_form" ||
          v?.method === "inverse_power_weak_pairings") && (
          <p className="mt-3 text-sm text-muted">{result.message}</p>
        )}

      {shown && !result.singular && result.restrictions_latex.length > 0 && (
        <div className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn" data-testid="restrictions">
          <div>Valid only where</div>
          <ul className="mt-1">
            {result.restrictions_latex.map((r) => (
              <li key={r} className="overflow-x-auto text-ink">
                <Math latex={r} />
              </li>
            ))}
          </ul>
          <p className="mt-1 text-xs">
            This says where the coordinates break down, not whether the field is singular
            {result.restrictions_complete
              ? "."
              : "; there may be more restrictions that were not determined."}
          </p>
        </div>
      )}

      {result.model_check && result.model_check.status !== "failed" && (
        <p className="mt-3 text-xs text-muted" data-testid="model-check">
          {result.model_check.status === "passed"
            ? `Evaluated on exact solutions of the premises: consistent with ${result.model_check.models} of them at ${result.model_check.points} points. Evidence, not a verification.`
            : `Not evaluated on exact solutions: ${result.model_check.note}`}
        </p>
      )}

      {v && (
        <details className="mt-3">
          <summary className="cursor-pointer text-sm font-medium">
            How it was checked{" "}
            {v.method !== "inverse_power_weak_pairings" &&
              `(${v.points_agreed} of ${v.points_checked} points)`}
          </summary>
          <ul className="mt-1 space-y-1 text-xs">
            {v.checks.map((c) => (
              <li key={c.name}>
                {c.name}: {c.passed === true ? "passed" : c.passed === false ? "failed" : "not run"}
                {c.note ? <span className="text-muted"> — {c.note}</span> : null}
              </li>
            ))}
          </ul>
          <p className="mt-1 text-xs text-muted">
            {v.method === "inverse_power_weak_pairings"
              ? v.note
              : "An independent reading of the input by finite differences in Cartesian coordinates. Numerical agreement is evidence, not a proof."}
          </p>
        </details>
      )}

      {result.assumptions_used.length > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-sm font-medium">Assumptions</summary>
          <ul className="mt-1 list-disc pl-5 text-sm">
            {result.assumptions_used.map((a) => (
              <li key={a}>{a}</li>
            ))}
          </ul>
        </details>
      )}

      {result.conventions.length > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-sm font-medium">Conventions</summary>
          <ul className="mt-1 space-y-1 text-sm">
            {result.conventions.map((c) => (
              <li key={c} className="min-w-0 break-words">
                {c}
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
