import { useState } from "react";
import { CopyMath as Formula } from "@/components/copyable-math";
import {
  contourRequestFromMvn,
  parseProbabilities,
  plotRequestFromMvnView,
} from "@/lib/plot-request";
import type { MvnProvenance, MvnReason, MvnResult } from "@/lib/chat-types";
import { Numbered } from "./equation-number";
import type { PlotToolArgs } from "@/lib/plot-types";
import { StatusPill } from "../result-panel";
import { useMotionRunner } from "./motion-runner";

/** A refusal in plain words, one sentence for each reason the engine can give. */
export const MVN_REASON_TEXT: Record<MvnReason, string> = {
  dimension_unsupported:
    "Only a Normal distribution of two components is supported: give a mean of two entries and a 2 by 2 covariance.",
  not_symmetric:
    "The covariance matrix is not symmetric, so it is not a covariance. Minerva does not symmetrise it for you.",
  not_positive_definite:
    "The covariance matrix is not positive definite, so it describes no Normal distribution.",
  singular_covariance:
    "The covariance matrix is singular, so the distribution has no density. Minerva does not use a pseudoinverse.",
  map_singular:
    "The linear map is singular: its image is a degenerate distribution without a density, which is not supported.",
  independence_not_declared: "The likelihood needs independent pairs sharing the same joint model.",
  sample_size_invalid: "Give a distinct positive sample-size symbol or a count from 1 to 64.",
  sample_index_unavailable: "No unused single-letter sample index is available.",
  variables_missing: "The two components need names (for example x and y) for this operation.",
  index_invalid:
    "The component named is not one of the two components, or the value to condition on was not given for exactly one of them.",
  parse_error: "An entry could not be read, or the input is incomplete.",
  verification_failed:
    "The result did not pass its independent numerical check, so it is not shown.",
  resource_limit: "The computation reached a resource limit.",
};

const HEADING: Record<MvnResult["action"], string> = {
  density: "Density",
  iid_likelihood: "Likelihood of independent pairs",
  moments: "Moments",
  marginal: "Marginal distribution",
  conditional: "Conditional distribution",
  affine: "Linear image",
};

function column(entries: string[]): string {
  return entries.length === 1
    ? (entries[0] ?? "")
    : `\\begin{pmatrix}${entries.join(" \\\\ ")}\\end{pmatrix}`;
}

function matrix(rows: string[][]): string {
  const first = rows[0] ?? [];
  if (rows.length === 1 && first.length === 1) return first[0] ?? "";
  return `\\begin{pmatrix}${rows.map((r) => r.join(" & ")).join(" \\\\ ")}\\end{pmatrix}`;
}

function checkText(c: MvnResult["checks"][number]): string {
  return `${c.method}: ${c.points_agreed} of ${c.points_checked} agree${c.passed ? "" : " (FAILED)"}`;
}

/** "Bivariate Normal" for exactly two components, "Multivariate Normal" for three or four (never "Bivariate"). */
export function mvnFamilyName(components: number): string {
  return components === 2 ? "Bivariate Normal" : "Multivariate Normal";
}

/**
 * The bivariate or multivariate Normal: the model parameters, requested quantities, and how they were checked.
 * The card uses the engine's result, which exists only if the independent numerical check of the printed
 * answer agreed; the evidence is worded as numerical ("checked", never "proved"). A result that holds given a
 * condition the declared assumptions cannot decide says so above the result. A mean and covariance the user
 * never wrote are labelled as the assistant's.
 */
export function MvnCard({
  result,
  provenance,
  given,
  headingId = "mvn-heading",
}: {
  result: MvnResult;
  provenance?: MvnProvenance;
  /** conditional only: the component fixed and its value, as the request stated them */
  given?: Record<string, string>;
  headingId?: string;
}) {
  const shown = result.status === "ok";
  const conditional = shown && (result.evidence === "conditional" || result.premises.length > 0);
  const open = result.conditions.filter((c) => !c.established);
  const names = result.variables.join(", ");
  const components = result.input_mean_text.length || result.mean_latex.length;
  const family = mvnFamilyName(components);
  const oneDimensional = result.mean_latex.length === 1;
  const reason = result.reason ? MVN_REASON_TEXT[result.reason] : null;
  const label = provenance && provenance.who !== "user" ? provenance.label : null;
  const run = useMotionRunner()?.plot;
  const model = shown ? contourRequestFromMvn(result) : null;
  const view = shown ? plotRequestFromMvnView(result) : null;

  return (
    <section aria-labelledby={headingId} className="rounded-lg border border-rule bg-raised p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="font-serif text-xl">
          {family}: {HEADING[result.action].toLowerCase()}
        </h3>
        <StatusPill
          status={result.status}
          okLabel={conditional ? "Holds given a premise" : "Numerically checked"}
        />
      </div>

      {label && (
        <div
          role="note"
          data-testid="assumed-note"
          className="mt-3 rounded-md border border-warn/50 bg-warn-soft/40 px-3 py-2 text-xs"
        >
          <p className="font-medium text-warn">{label.charAt(0).toUpperCase() + label.slice(1)}</p>
          {provenance && provenance.values.length > 0 && (
            <p className="mt-1 text-muted">Not written by you: {provenance.values.join(", ")}</p>
          )}
          <p className="mt-1 text-muted">
            The result holds for these values. Confirm or change them.
          </p>
        </div>
      )}

      {!shown && (
        <div className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn" data-testid="refusal">
          {reason && <p>{reason}</p>}
          {result.message && <p className={reason ? "mt-1 text-xs" : ""}>{result.message}</p>}
          <p className="mt-1 text-xs">No result is shown.</p>
        </div>
      )}

      {conditional && (
        <div
          className="mt-3 rounded border border-rule bg-sunk px-3 py-2 text-sm"
          data-testid="premises"
        >
          <div className="text-xs uppercase tracking-wide text-muted">
            Holds only given (Minerva does not check these)
          </div>
          <ul className="mt-1 space-y-1">
            {open.length > 0
              ? open.map((c, i) => (
                  <li key={`${i}-${c.latex}`} className="min-w-0">
                    <span className="overflow-x-auto">
                      <Formula latex={c.latex} />
                    </span>
                    <span className="text-muted"> · {c.how}</span>
                  </li>
                ))
              : result.premises.map((p) => <li key={p}>{p}</li>)}
          </ul>
        </div>
      )}

      {shown && (
        <div className="mt-3 space-y-1" data-testid="distribution">
          {/* not uppercase: the component names are case-sensitive (x is not X) */}
          <div className="text-xs text-muted">
            {result.action === "density" || result.action === "moments"
              ? `Distribution of (${names})`
              : result.action === "conditional" && given
                ? `Distribution of ${names} given ${Object.entries(given)
                    .map(([k, v]) => `${k} = ${v}`)
                    .join(", ")}`
                : `Distribution of ${names}`}
          </div>
          <div className="overflow-x-auto">
            <Formula latex={`\\mu = ${column(result.mean_latex)}`} display label="Mean" />
          </div>
          <div className="overflow-x-auto">
            <Formula
              latex={`${oneDimensional ? "\\sigma^{2}" : "\\Sigma"} = ${matrix(result.covariance_latex)}`}
              display
              label="Covariance"
            />
          </div>
          {result.density_latex && (
            <div className="overflow-x-auto">
              <Formula latex={`f(${names}) = ${result.density_latex}`} display label="Density" />
            </div>
          )}
          {result.likelihood_latex && (
            <div className="overflow-x-auto">
              <Numbered k="likelihood">
                <Formula latex={`L = ${result.likelihood_latex}`} display label="Likelihood" />
              </Numbered>
            </div>
          )}
          {result.log_likelihood_latex && (
            <div className="overflow-x-auto">
              <Numbered k="log_likelihood">
                <Formula
                  latex={`\\log L = ${result.log_likelihood_latex}`}
                  display
                  label="Log likelihood"
                />
              </Numbered>
            </div>
          )}
          {result.correlation_latex && (
            <div className="overflow-x-auto">
              <Formula latex={`\\rho = ${result.correlation_latex}`} display label="Correlation" />
            </div>
          )}
        </div>
      )}

      {shown && model && run && <ContoursForm run={run} model={model} />}
      {shown && view && run && (
        <div className="mt-3">
          <button
            type="button"
            onClick={() => void run(view)}
            className="rounded border border-accent px-3 py-1 text-sm font-medium text-accent hover:bg-accent-soft"
          >
            Plot this density
          </button>
          <span className="ml-2 text-xs text-muted">
            The window is chosen by the engine and shown with the probability outside it.
          </span>
        </div>
      )}

      {shown && (
        <div className="mt-3 text-xs text-muted" data-testid="checks">
          <p>
            {result.action === "iid_likelihood"
              ? result.message
              : "Checked numerically by quadrature of the printed result: evidence, not a proof."}
          </p>
          <ul className="mt-1 list-disc pl-5">
            {result.checks.map((c, i) => (
              <li key={`${i}-${c.kind}`} className={c.passed ? "" : "text-bad"}>
                {checkText(c)}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

/** Asks which probabilities the contours should enclose: nothing is prefilled, and nothing is sent without them. */
function ContoursForm({
  run,
  model,
}: {
  run: (request: PlotToolArgs) => Promise<void>;
  model: { mean: string[]; covariance: string[][] };
}) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const probabilities = parseProbabilities(text);
    if (typeof probabilities === "string") {
      setError(probabilities);
      return;
    }
    setError(null);
    setBusy(true);
    try {
      await run({ contour: { ...model, probabilities } });
    } catch {
      setError("The contours could not be drawn.");
    } finally {
      setBusy(false);
    }
  }

  if (!open) {
    return (
      <div className="mt-3">
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="rounded border border-accent px-3 py-1 text-sm font-medium text-accent hover:bg-accent-soft"
        >
          Contours
        </button>
        <span className="ml-2 text-xs text-muted">
          Draws the ellipses that enclose probabilities you choose.
        </span>
      </div>
    );
  }
  return (
    <form onSubmit={submit} className="mt-3 flex flex-wrap items-end gap-3" aria-label="Contours">
      <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
        Probabilities to enclose
        <input
          value={text}
          placeholder="e.g. 0.5, 0.9"
          onChange={(e) => setText(e.target.value)}
          className="w-40 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink"
        />
      </label>
      <button
        type="submit"
        disabled={busy}
        className="rounded bg-accent px-3 py-1.5 text-sm font-medium text-accent-ink disabled:opacity-50"
      >
        {busy ? "Drawing…" : "Draw contours"}
      </button>
      {error && (
        <p role="alert" className="w-full text-sm text-bad">
          {error}
        </p>
      )}
    </form>
  );
}
