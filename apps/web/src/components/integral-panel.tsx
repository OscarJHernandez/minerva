"use client";

import { Math } from "@minerva/ui/math";
import { useId, useState } from "react";
import type { IntegrateResult } from "@/lib/types";
import { StatusPill } from "./result-panel";
import { StrategyBlock } from "./strategy-block";

const VERDICT_WORDS: Record<string, string> = {
  converges_absolutely: "Converges absolutely",
  converges_conditionally: "Converges conditionally (the integral of the absolute value diverges)",
  diverges: "Diverges",
  pv_only: "Diverges as an ordinary integral; the Cauchy principal value exists",
  conditional: "Converges only under a condition on the parameter",
  not_verified: "Convergence not verified",
};

const ROLE_WORDS: Record<string, string> = {
  lower_end: "lower end",
  upper_end: "upper end",
  interior: "interior point",
  minus_infinity: "at minus infinity",
  plus_infinity: "at infinity",
};

function ImproperBlock({ result }: { result: IntegrateResult }) {
  const rep = result.improper;
  if (!rep) return null;
  return (
    <div className="mt-2" data-testid="improper-block">
      <div className="text-xs uppercase tracking-wide text-muted">Convergence</div>
      <p className="text-lg">{VERDICT_WORDS[rep.verdict] ?? rep.verdict}</p>
      {rep.condition_latex && (
        <p className="text-sm">
          Converges exactly when <Math latex={rep.condition_latex} /> (the parameter is declared
          real).
        </p>
      )}
      {rep.points.length > 0 && (
        <ul className="mt-1 space-y-1 text-sm text-muted">
          {rep.points.map((p, i) => (
            <li key={`${p.location_latex}-${p.role}-${i}`}>
              <Math latex={p.location_latex} /> ({ROLE_WORDS[p.role] ?? p.role}):{" "}
              {(VERDICT_WORDS[p.verdict] ?? p.verdict).split(" (")[0]?.toLowerCase()}
              {p.leading_latex && (
                <>
                  {"; leading term "}
                  <Math latex={p.leading_latex} />
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-1 text-xs text-muted">
        Decided by an exact comparison test; quadrature only checks a value, never convergence.
      </p>
    </div>
  );
}

export function IntegralPanel({ result }: { result: IntegrateResult }) {
  const headingId = useId();
  const [copied, setCopied] = useState(false);
  const v = result.verification;
  const shown = result.status === "ok" && result.result_latex;

  return (
    <section aria-labelledby={headingId} className="rounded-lg border border-rule bg-raised p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 id={headingId} className="font-serif text-xl">
          Integrate
        </h2>
        <StatusPill status={result.status} okLabel="Integrated, numerically checked" />
      </div>

      {result.input_latex && (
        <div className="mt-4">
          <div className="text-xs uppercase tracking-wide text-muted">Input as read</div>
          <Math latex={result.input_latex} display />
        </div>
      )}

      {result.notation_latex && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">Integral taken</div>
          <Math latex={result.notation_latex} display />
        </div>
      )}

      {shown && result.result_latex && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">
            {result.parameter
              ? "Derivative"
              : result.integral_kind === "principal_value"
                ? "Cauchy principal value (not the value of the integral)"
                : result.definite
                  ? "Value"
                  : "Antiderivative"}
          </div>
          <Math latex={result.result_latex} display className="text-2xl" label="Result" />
          {result.numeric && <p className="text-sm text-muted">≈ {result.numeric}</p>}
          <button
            type="button"
            className="mt-1 text-xs text-accent hover:underline"
            onClick={async () => {
              await navigator.clipboard?.writeText(result.result_latex ?? "");
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? "Copied" : "Copy LaTeX"}
          </button>
        </div>
      )}

      <ImproperBlock result={result} />

      {result.claim_verdict && (
        <div className="mt-2" data-testid="claim-verdict">
          <div className="text-xs uppercase tracking-wide text-muted">Your value</div>
          {result.claimed_latex && <Math latex={result.claimed_latex} display />}
          <p className="text-sm">
            {result.claim_verdict === "confirmed"
              ? "Agrees with the verified value."
              : result.claim_verdict === "differs"
                ? "Differs from the verified value (the value is not shown)."
                : "Could not be confirmed."}
          </p>
        </div>
      )}

      {result.status === "ok" && result.representation_latex && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">
            Representation (the remaining integral is not evaluated; not a closed form)
          </div>
          <Math latex={result.representation_latex} display label="Representation" />
        </div>
      )}

      {result.status === "ok" && result.leibniz && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">Leibniz rule</div>
          <dl className="grid grid-cols-[auto_1fr] items-center gap-x-4 gap-y-1 text-sm">
            <dt className="text-muted">f(b) b&apos;</dt>
            <dd>
              <Math latex={result.leibniz.upper_term_latex} />
            </dd>
            <dt className="text-muted">f(a) a&apos; (subtracted)</dt>
            <dd>
              <Math latex={result.leibniz.lower_term_latex} />
            </dd>
            <dt className="text-muted">Remaining integral</dt>
            <dd>
              <Math latex={result.leibniz.integral_latex} />
              {result.leibniz.integral_value_latex && (
                <>
                  {" = "}
                  <Math latex={result.leibniz.integral_value_latex} />
                </>
              )}
            </dd>
            <dt className="text-muted">Finite-difference check</dt>
            <dd>
              {result.leibniz.verification.points_agreed} of{" "}
              {result.leibniz.verification.points_checked} parameter values agree with a derivative
              of quadrature of the original integral
            </dd>
          </dl>
          {result.leibniz.established.map((c) => (
            <p key={c} className="mt-1 text-sm text-muted">
              Established: {c}
            </p>
          ))}
        </div>
      )}

      {result.conditions_latex.length > 0 && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">Needs</div>
          <ul className="space-y-1">
            {result.conditions_latex.map((c) => (
              <li key={c}>
                <Math latex={c} />
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.result_kind === "numeric" && result.numeric && (
        <div className="mt-2">
          <div className="text-xs uppercase tracking-wide text-muted">Numerical estimate</div>
          <p className="text-2xl">≈ {result.numeric}</p>
          <p className="text-sm text-muted">
            estimated error {result.numeric_error}; no closed form was found
          </p>
        </div>
      )}
      {result.strategy && <StrategyBlock strategy={result.strategy} />}

      <p className="mt-3 text-sm text-muted">{result.message}</p>
      {result.notes.map((note) => (
        <p key={note} className="mt-1 text-sm text-warn">
          {note}
        </p>
      ))}

      {result.quadrature && (
        <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
          <dt className="text-muted">Quadrature check</dt>
          <dd>
            {result.quadrature.points_agreed} of {result.quadrature.points_checked} sample
            {result.quadrature.points_checked === 1 ? "" : "s"} agree with independent numerical
            integration
          </dd>
          <dt className="text-muted">Computed in</dt>
          <dd>{result.duration_ms} ms</dd>
        </dl>
      )}

      {v && (
        <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
          <dt className="text-muted">Numeric check</dt>
          <dd>
            {`${v.points_agreed} of ${v.points_checked} sample points agree`}
            {v.branches_checked > 1 && `, over ${v.branches_checked} cases`}
          </dd>
          <dt className="text-muted">Directions</dt>
          <dd>
            {v.directions.join(" and ")}
            {v.directions.includes("imaginary") && " (complex variable: both must agree)"}
          </dd>
          <dt className="text-muted">Symbolic check</dt>
          <dd>
            {v.symbolic_zero === true
              ? "The symbolic derivative minus the integrand simplifies to 0"
              : "Not established (the numeric check decides)"}
          </dd>
          <dt className="text-muted">Computed in</dt>
          <dd>{result.duration_ms} ms</dd>
        </dl>
      )}
    </section>
  );
}
