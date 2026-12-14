"use client";

import { useState } from "react";
import { ApiError } from "@/lib/api";
import { baseOf } from "@/lib/complex-plane-form";
import type { ComplexPlaneArgs, ComplexPlaneResult, PlaneWindow } from "@/lib/complex-plane-types";
import { ComplexExplorer, type ExplorerRun } from "../complex/complex-explorer";
import { ComplexRefusal, ComplexResults } from "../complex/complex-results";
import { StatusPill } from "../result-panel";
import { useMotionRunner } from "./motion-runner";

/** The window of a card: the one the user gave, else the one the engine's grid covers. */
function windowOf(
  request: ComplexPlaneArgs | undefined,
  result: ComplexPlaneResult,
): PlaneWindow | null {
  if (request?.window) return request.window;
  const g = result.grid;
  return g ? { re: g.re, im: g.im } : null;
}

/**
 * A complex-plane picture in a conversation: the domain colouring the engine sampled, the singular points
 * and zeros it confirmed, and a contour to drag, draw and check. What the user drags or draws is theirs:
 * each check goes to the engine without the model, and its answer replaces the one on the card. The picture
 * is samples, never a proof.
 */
export function ComplexPlaneCard({
  result,
  request,
  headingId = "complex-heading",
}: {
  result: ComplexPlaneResult;
  request?: ComplexPlaneArgs;
  headingId?: string;
}) {
  const run = useMotionRunner()?.complexPlane;
  const [picture, setPicture] = useState<ComplexPlaneResult | null>(result.grid ? result : null);
  const initialAnalysis = result.grid || (result.status !== "ok" && !result.action) ? null : result;
  const [analysis, setAnalysis] = useState<ComplexPlaneResult | null>(initialAnalysis);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const win = windowOf(request, picture ?? result);

  async function onRun(r: ExplorerRun): Promise<ComplexPlaneResult | null> {
    if (!run || !request) return null;
    setBusy(true);
    setError(null);
    try {
      const next = await run({ ...baseOf(request), ...r });
      if (next?.grid) setPicture(next);
      else if (next) setAnalysis(next);
      return next;
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "The request could not be run.");
      return null;
    } finally {
      setBusy(false);
    }
  }

  const shown = picture ?? result;
  const pictureRefused =
    !picture && result.grid == null && result.action === "picture" && result.status !== "ok";

  return (
    <section
      aria-labelledby={headingId}
      className="rounded-lg border border-rule bg-raised p-5"
      data-testid="complex-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="font-serif text-xl">
          Complex plane
        </h3>
        <StatusPill status={shown.status} okLabel={picture ? "Drawn from samples" : "Checked"} />
      </div>
      {request?.expression && (
        <p className="mt-1 font-mono text-xs text-muted">f(z) = {request.expression}</p>
      )}

      {pictureRefused && (
        <div className="mt-3">
          <ComplexRefusal result={result} />
          <p className="mt-1 text-xs text-warn">No picture is shown.</p>
        </div>
      )}

      {win && (picture || result.status === "ok") && (
        <div className="mt-3">
          <ComplexExplorer
            window={win}
            picture={picture}
            initialAnalysis={initialAnalysis}
            initialContour={request?.contour ?? null}
            busy={busy}
            error={error}
            canRun={Boolean(run && request)}
            onRun={onRun}
          />
        </div>
      )}

      {!win && !pictureRefused && (
        <div className="mt-3">
          <ComplexResults
            result={analysis ?? result}
            points={picture?.points ?? result.points ?? []}
          />
          <p className="mt-2 text-xs text-muted">
            This answer has no window, so there is no picture. Ask for one with a region of your
            choice.
          </p>
        </div>
      )}
    </section>
  );
}
