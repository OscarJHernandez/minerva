"use client";

import { useState } from "react";
import { ApiError } from "@/lib/api";
import type { PlotProvenance, PlotReason, PlotResult, PlotToolArgs } from "@/lib/plot-types";
import { formatValue } from "@/lib/plot-export";
import { PlotFigure } from "../plot-figure";
import { StatusPill } from "../result-panel";
import { useMotionRunner } from "./motion-runner";

/** A refusal in plain words, one sentence for each reason the engine can give. */
export const PLOT_REASON_TEXT: Record<PlotReason, string> = {
  window_missing:
    "An expression needs the interval to draw it on. Give the lower and upper end; Minerva does not choose it.",
  window_invalid: "The window must be two finite numbers with the lower end below the upper end.",
  not_numeric:
    "A plot needs numbers: every symbol other than the variable must have a value. Give them.",
  parse_error: "The expression could not be read, or the input is incomplete.",
  unsupported_family: "Minerva does not know this family of distributions.",
  parameter_invalid: "A parameter lies outside the parameter space of the family.",
  parameter_missing:
    "A parameter of the family has no value. Give it; Minerva does not choose one.",
  too_many_curves: "Too many curves in one plot.",
  too_many_contours: "At most 6 contours at once.",
  probability_missing:
    "Contours enclose probabilities you choose, for example 0.5 and 0.9. Give them; Minerva has no default.",
  probability_invalid: "A probability must be strictly between 0 and 1, and each listed once.",
  dimension_unsupported: "Contours are drawn for a Normal distribution of two components only.",
  not_symmetric:
    "The covariance matrix is not symmetric, so it is not a covariance. Minerva does not symmetrise it for you.",
  not_positive_definite:
    "The covariance matrix is not positive definite, so it describes no Normal distribution.",
  singular_covariance:
    "The covariance matrix is singular (or too close to it to check), so there are no contours to draw.",
  verification_failed: "The contours did not pass their independent checks, so none is shown.",
  nothing_to_plot: "There is nothing to draw in this window.",
  resource_limit: "The computation reached a resource limit.",
};

/**
 * A plot in a conversation: the curves the engine sampled, with their gaps and window, and a small form to
 * draw them again on a window the user types. The picture is samples, never a proof, and nothing in it is a
 * verified formula; a window or number the user never wrote is labelled as the assistant's.
 */
export function PlotCard({
  result,
  request,
  provenance,
  headingId = "plot-heading",
}: {
  result: PlotResult;
  request?: PlotToolArgs;
  provenance?: PlotProvenance;
  headingId?: string;
}) {
  const run = useMotionRunner()?.plot;
  const first = result.curves[0];
  const isContour = request?.contour != null || (result.contours ?? []).length > 0;
  // Empty, with the current window as a placeholder: a redraw sends only what the user typed, so an engine
  // window (and its measured tail) or an assistant's window is never passed off as the user's.
  const [lower, setLower] = useState("");
  const [upper, setUpper] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const shown = result.status === "ok";
  const reason = result.reason ? PLOT_REASON_TEXT[result.reason] : null;
  const label = provenance && provenance.who !== "user" ? provenance.label : null;
  const chosen = result.curves.some((c) => c.window_chosen_by_engine);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!run || !request) return;
    if (lower.trim() === "" || upper.trim() === "") {
      setError("Give both ends of the window.");
      return;
    }
    setError(null);
    setBusy(true);
    try {
      await run({ ...request, window: { lower: lower.trim(), upper: upper.trim() } });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The request could not be run.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby={headingId} className="rounded-lg border border-rule bg-raised p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="font-serif text-xl">
          Plot
        </h3>
        <StatusPill status={result.status} okLabel="Drawn from samples" />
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
          <p className="mt-1 text-muted">The picture shows these values. Confirm or change them.</p>
        </div>
      )}

      {!shown && (
        <div className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn" data-testid="refusal">
          {reason && <p>{reason}</p>}
          {result.message && <p className={reason ? "mt-1 text-xs" : ""}>{result.message}</p>}
          <p className="mt-1 text-xs">No picture is shown.</p>
        </div>
      )}

      {shown && <PlotFigure result={result} />}

      {run && request && !isContour && (
        <form onSubmit={submit} className="mt-4 flex flex-wrap items-end gap-3" aria-label="Window">
          <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
            {chosen ? "Lower end (chosen by Minerva)" : "Lower end"}
            <input
              value={lower}
              placeholder={first ? formatValue(first.lower) : ""}
              onChange={(e) => setLower(e.target.value)}
              inputMode="decimal"
              className="w-28 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink"
            />
          </label>
          <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
            {chosen ? "Upper end (chosen by Minerva)" : "Upper end"}
            <input
              value={upper}
              placeholder={first ? formatValue(first.upper) : ""}
              onChange={(e) => setUpper(e.target.value)}
              inputMode="decimal"
              className="w-28 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink"
            />
          </label>
          <button
            type="submit"
            disabled={busy}
            className="rounded bg-accent px-3 py-1.5 text-sm font-medium text-accent-ink disabled:opacity-50"
          >
            {busy ? "Drawing…" : "Redraw on this window"}
          </button>
          {error && (
            <p role="alert" className="w-full text-sm text-bad">
              {error}
            </p>
          )}
        </form>
      )}
    </section>
  );
}
