"use client";

import { useMemo } from "react";
import { formatComplex, framingWindow, readRequest } from "@/lib/complex-plane";
import type { MvnProvenance } from "@/lib/chat-types";
import type { ComplexPlaneArgs, ComplexPlaneResult, PlaneWindow } from "@/lib/complex-plane-types";
import { ComplexExplorer } from "../complex/complex-explorer";
import { ComplexRefusal, ComplexResults } from "../complex/complex-results";
import { StatusPill } from "../result-panel";

/**
 * The window of a card: the one the user gave, else the one the engine's grid covers, else (a contour or an
 * integral asked for without a window) one that frames the contour and its marked points. That one is for
 * drawing only: no picture was computed for it and it is never sent as the user's window.
 */
function windowOf(
  request: ComplexPlaneArgs | undefined,
  result: ComplexPlaneResult,
): { window: PlaneWindow; framed: boolean } | null {
  if (request?.window) return { window: request.window, framed: false };
  const g = result.grid;
  if (g) return { window: { re: g.re, im: g.im }, framed: false };
  if (result.status !== "ok") return null;
  const framed = framingWindow(result.path, result.points ?? []);
  return framed ? { window: framed, framed: true } : null;
}

/**
 * A complex-plane picture in a conversation: the domain colouring the engine sampled, the singular points
 * and zeros it confirmed, and the contour's answer written as sentences. The card has no controls: to change
 * anything, say so in the conversation, or write the same statements in the workbench. The picture is
 * samples, never a proof.
 */
export function ComplexPlaneCard({
  result,
  request: stored,
  provenance,
  headingId = "complex-heading",
}: {
  result: ComplexPlaneResult;
  request?: ComplexPlaneArgs;
  /** who wrote the window, contour and numbers: what no message of the user wrote is labelled as the assistant's */
  provenance?: MvnProvenance;
  headingId?: string;
}) {
  const request = useMemo(() => readRequest(stored), [stored]);
  const picture = result.grid ? result : null;
  const analysis = result.grid || (result.status !== "ok" && !result.action) ? null : result;
  const chosen = useMemo(() => windowOf(request, picture ?? result), [request, picture, result]);
  const win = chosen?.window ?? null;
  const framed = chosen?.framed ?? false;
  const label = provenance && provenance.who !== "user" ? provenance.label : null;

  const shown = result;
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
          <p className="mt-1 text-muted">The result holds for these values only.</p>
        </div>
      )}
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
            contour={request?.contour ?? null}
            answer={analysis && analysis.action !== "residue" ? analysis : null}
            residues={
              analysis?.action === "residue" && request?.point
                ? [
                    {
                      label: `at ${formatComplex(request.point[0], request.point[1], 4)}`,
                      result: analysis,
                    },
                  ]
                : []
            }
          />
          {framed && (
            <p className="mt-1 text-xs text-muted" data-testid="framed-note">
              You gave no window, so the figure is framed around the contour and the marked points.
              No picture of f was drawn, and this frame is not a window you chose.
            </p>
          )}
        </div>
      )}

      {!win && !pictureRefused && (
        <div className="mt-3">
          <ComplexResults result={analysis ?? result} points={result.points ?? []} />
          <p className="mt-2 text-xs text-muted">
            This answer has no window, so there is no picture. Ask for one with a region of your
            choice.
          </p>
        </div>
      )}
    </section>
  );
}
