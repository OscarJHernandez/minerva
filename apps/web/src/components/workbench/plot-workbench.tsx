"use client";

import { useState } from "react";
import { ApiError, api } from "@/lib/api";
import { BLANK_PLOT_FORM, buildPlotRequest, type PlotForm } from "@/lib/plot-form";
import type { PlotResult } from "@/lib/plot-types";
import { PLOT_REASON_TEXT } from "../chat/plot-card";
import { PlotFigure } from "../plot-figure";
import { StatusPill } from "../result-panel";

const FIELD =
  "min-w-0 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink disabled:opacity-50";

function Labelled({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
      {label}
      {children}
    </label>
  );
}

/**
 * Plot mode: an expression of one variable on a window the user types. Nothing here calls a model, the window
 * has no default and the picture is samples, never a proof. The result is not saved: a plot is a picture.
 */
export function PlotWorkbench({ onUnauthorized }: { onUnauthorized?: () => void }) {
  const [form, setForm] = useState<PlotForm>(BLANK_PLOT_FORM);
  const [result, setResult] = useState<PlotResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  function set<K extends keyof PlotForm>(key: K, value: PlotForm[K]) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const built = buildPlotRequest(form);
    if (!built.ok) {
      setError(built.error);
      return;
    }
    setError(null);
    setBusy(true);
    try {
      setResult(await api.plot(built.args));
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) onUnauthorized?.();
      setError(err instanceof ApiError ? err.message : "The request could not be run.");
    } finally {
      setBusy(false);
    }
  }

  const reason = result?.reason ? PLOT_REASON_TEXT[result.reason] : null;

  return (
    <section aria-labelledby="plot-workbench-heading" className="space-y-4">
      <h2 id="plot-workbench-heading" className="font-serif text-xl">
        Plot a function
      </h2>
      <p className="text-sm text-muted">
        Draws an expression of one variable on the window you give. Every other symbol needs a
        number written into the expression. A plot shows samples; it is not a proof.
      </p>
      <form onSubmit={submit} className="space-y-3" aria-label="Plot">
        <div className="grid gap-3 sm:grid-cols-[1fr_8rem_8rem]">
          <Labelled label="Expression">
            <input
              value={form.expression}
              onChange={(e) => set("expression", e.target.value)}
              placeholder={form.format === "text" ? "sin(x)/x" : "\\frac{\\sin x}{x}"}
              className={FIELD}
              spellCheck={false}
            />
          </Labelled>
          <Labelled label="Variable">
            <input
              value={form.variable}
              onChange={(e) => set("variable", e.target.value)}
              className={FIELD}
              spellCheck={false}
            />
          </Labelled>
          <Labelled label="Syntax">
            <select
              value={form.format}
              onChange={(e) => set("format", e.target.value as PlotForm["format"])}
              className={FIELD}
            >
              <option value="text">Text</option>
              <option value="latex">LaTeX</option>
            </select>
          </Labelled>
        </div>
        <div className="flex flex-wrap items-end gap-3">
          <Labelled label="Window: lower end">
            <input
              value={form.lower}
              onChange={(e) => set("lower", e.target.value)}
              inputMode="decimal"
              className={`${FIELD} w-28`}
            />
          </Labelled>
          <Labelled label="Window: upper end">
            <input
              value={form.upper}
              onChange={(e) => set("upper", e.target.value)}
              inputMode="decimal"
              className={`${FIELD} w-28`}
            />
          </Labelled>
          <button
            type="submit"
            disabled={busy}
            className="rounded bg-accent px-4 py-1.5 text-sm font-medium text-accent-ink disabled:opacity-50"
          >
            {busy ? "Drawing…" : "Plot"}
          </button>
        </div>
        {error && (
          <p role="alert" className="text-sm text-bad">
            {error}
          </p>
        )}
      </form>

      {result && (
        <div className="rounded-lg border border-rule bg-raised p-5" data-testid="plot-result">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-serif text-lg">Plot</h3>
            <StatusPill status={result.status} okLabel="Drawn from samples" />
          </div>
          {result.status !== "ok" && (
            <div className="mt-3 rounded bg-warn-soft p-3 text-sm text-warn" data-testid="refusal">
              {reason && <p>{reason}</p>}
              {result.message && <p className={reason ? "mt-1 text-xs" : ""}>{result.message}</p>}
              <p className="mt-1 text-xs">No picture is shown.</p>
            </div>
          )}
          {result.status === "ok" && <PlotFigure result={result} />}
        </div>
      )}
    </section>
  );
}
