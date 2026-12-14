"use client";

import { useMemo, useState } from "react";
import { ApiError, api } from "@/lib/api";
import {
  BLANK_COMPLEX_FORM,
  SUGGESTED_WINDOW,
  buildBase,
  buildPicture,
  type ComplexForm,
} from "@/lib/complex-plane-form";
import type { ComplexPlaneResult, PlaneWindow } from "@/lib/complex-plane-types";
import { ComplexExplorer, type ExplorerRun } from "../complex/complex-explorer";
import { ComplexRefusal } from "../complex/complex-results";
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
 * Complex-plane mode: a function of z drawn as a domain colouring on a window the user types, with a
 * contour to drag or draw and the integral and residues checked by the engine. No model is involved. The
 * window and every contour number are the user's; the picture is samples, never a proof.
 */
export function ComplexWorkbench({ onUnauthorized }: { onUnauthorized?: () => void }) {
  const [form, setForm] = useState<ComplexForm>(BLANK_COMPLEX_FORM);
  const [picture, setPicture] = useState<ComplexPlaneResult | null>(null);
  const [shownWindow, setShownWindow] = useState<PlaneWindow | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // every input the picture was drawn from: when it differs from the form, the picture is out of date
  const [drawnKey, setDrawnKey] = useState<string | null>(null);
  const formKey = useMemo(
    () =>
      JSON.stringify([
        form.expression.trim(),
        form.variable.trim() || "z",
        form.format,
        form.parameters.trim(),
        form.reLo.trim(),
        form.reHi.trim(),
        form.imLo.trim(),
        form.imHi.trim(),
        form.resolution.trim(),
        form.cutLog.trim(),
        form.cutSqrt.trim(),
        form.cutPow.trim(),
      ]),
    [form],
  );

  function set<K extends keyof ComplexForm>(key: K, value: ComplexForm[K]) {
    setForm((f) => ({ ...f, [key]: value }));
  }

  function fail(err: unknown, setter: (m: string) => void) {
    if (err instanceof ApiError && err.status === 401) onUnauthorized?.();
    setter(err instanceof ApiError ? err.message : "The request could not be run.");
  }

  async function draw(e: React.FormEvent) {
    e.preventDefault();
    const built = buildPicture(form);
    if (!built.ok) {
      setError(built.error);
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const result = await api.complexPlane(built.value);
      setPicture(result);
      setDrawnKey(formKey);
      setShownWindow(result.status === "ok" ? built.value.window! : null);
    } catch (err) {
      fail(err, setError);
    } finally {
      setBusy(false);
    }
  }

  async function run(r: ExplorerRun): Promise<ComplexPlaneResult | null> {
    const base = buildBase(form);
    if (!base.ok) {
      setRunError(base.error);
      return null;
    }
    setRunError(null);
    setBusy(true);
    try {
      return await api.complexPlane({ ...base.value, ...r });
    } catch (err) {
      fail(err, setRunError);
      return null;
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby="complex-workbench-heading" className="space-y-4">
      <h2 id="complex-workbench-heading" className="font-serif text-xl">
        Complex plane
      </h2>
      <p className="text-sm text-muted">
        Draw f(z) as a domain colouring, lay a contour on it, and check ∮ f dz against the residues.
        You choose the region, the contour and every number. A picture shows samples; it is not a
        proof.
      </p>
      <form onSubmit={draw} className="space-y-3" aria-label="Complex plane">
        <div className="grid gap-3 sm:grid-cols-[1fr_6rem_8rem]">
          <Labelled label="Function f(z)">
            <input
              value={form.expression}
              onChange={(e) => set("expression", e.target.value)}
              placeholder={form.format === "text" ? "1/(z**2+1)" : "\\frac{1}{z^2+1}"}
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
              onChange={(e) => set("format", e.target.value as ComplexForm["format"])}
              className={FIELD}
            >
              <option value="text">Text</option>
              <option value="latex">LaTeX</option>
            </select>
          </Labelled>
        </div>
        <Labelled label="Values of other symbols (a=2, b=0.5)">
          <input
            value={form.parameters}
            onChange={(e) => set("parameters", e.target.value)}
            className={FIELD}
            spellCheck={false}
          />
        </Labelled>
        <fieldset className="space-y-2">
          <legend className="text-xs text-muted">Window (the region to draw)</legend>
          <div className="flex flex-wrap items-end gap-3">
            <Labelled label="Re from">
              <input
                value={form.reLo}
                onChange={(e) => set("reLo", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="Re to">
              <input
                value={form.reHi}
                onChange={(e) => set("reHi", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="Im from">
              <input
                value={form.imLo}
                onChange={(e) => set("imLo", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="Im to">
              <input
                value={form.imHi}
                onChange={(e) => set("imHi", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="Resolution (32 to 320)">
              <input
                value={form.resolution}
                onChange={(e) => set("resolution", e.target.value)}
                inputMode="numeric"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <button
              type="button"
              onClick={() => setForm((f) => ({ ...f, ...SUGGESTED_WINDOW }))}
              className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
            >
              Use [-3, 3] × [-3, 3]
            </button>
          </div>
        </fieldset>
        <fieldset className="space-y-2">
          <legend className="text-xs text-muted">
            Branch cut directions in radians (empty: the principal branch, along the negative real
            axis)
          </legend>
          <div className="flex flex-wrap items-end gap-3">
            <Labelled label="log">
              <input
                value={form.cutLog}
                onChange={(e) => set("cutLog", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="sqrt">
              <input
                value={form.cutSqrt}
                onChange={(e) => set("cutSqrt", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <Labelled label="powers">
              <input
                value={form.cutPow}
                onChange={(e) => set("cutPow", e.target.value)}
                inputMode="decimal"
                className={`${FIELD} w-24`}
              />
            </Labelled>
            <button
              type="submit"
              disabled={busy}
              className="rounded bg-accent px-4 py-1.5 text-sm font-medium text-accent-ink disabled:opacity-50"
            >
              {busy && !picture ? "Drawing…" : "Draw picture"}
            </button>
          </div>
        </fieldset>
        {error && (
          <p role="alert" className="text-sm text-bad">
            {error}
          </p>
        )}
      </form>

      {!picture && (
        <p
          className="rounded-lg border border-dashed border-rule p-4 text-sm text-muted"
          data-testid="empty-state"
        >
          Choose the region of the plane to look at: the real and imaginary ends of the window.
          Minerva does not pick one for you. The button above fills in [-3, 3] × [-3, 3] if you want
          a start.
        </p>
      )}

      {picture && picture.status !== "ok" && (
        <div className="rounded-lg border border-rule bg-raised p-5" data-testid="complex-result">
          <StatusPill status={picture.status} />
          <div className="mt-3">
            <ComplexRefusal result={picture} />
            <p className="mt-1 text-xs text-warn">No picture is shown.</p>
          </div>
        </div>
      )}

      {picture && picture.status === "ok" && shownWindow && (
        <div className="rounded-lg border border-rule bg-raised p-5" data-testid="complex-result">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-serif text-lg">Picture</h3>
            <StatusPill status={picture.status} okLabel="Drawn from samples" />
          </div>
          <ComplexExplorer
            window={shownWindow}
            picture={picture}
            busy={busy}
            pictureStale={drawnKey !== formKey}
            error={runError}
            onRun={run}
          />
        </div>
      )}
    </section>
  );
}
