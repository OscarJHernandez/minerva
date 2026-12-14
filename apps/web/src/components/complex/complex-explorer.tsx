"use client";

import { useMemo, useState } from "react";
import type {
  ComplexPlaneResult,
  ComplexPoint,
  ContourSpec,
  PlaneWindow,
  Pt,
} from "@/lib/complex-plane-types";
import { formatComplex, previewWinding } from "@/lib/complex-plane";
import { ComplexPlaneFigure, type FigureWinding } from "./complex-plane-figure";
import { ComplexResults } from "./complex-results";
import { ContourEditor, useContourEditor } from "./contour-editor";

const BTN = "rounded bg-accent px-3 py-1.5 text-sm font-medium text-accent-ink disabled:opacity-50";
const BTN2 =
  "rounded border border-rule bg-raised px-3 py-1.5 text-sm text-ink hover:bg-sunk disabled:opacity-50";

export type ExplorerRun =
  | { action: "contour" | "integrate"; contour: ContourSpec }
  | { action: "residue"; point: Pt; laurent_order?: number };

/**
 * The picture, the contour editor, the three actions and what the engine answered, shared by the
 * workbench and the chat card. The parent owns the requests (it knows the expression and where to post);
 * this component owns what the user does on the picture. Winding numbers are the browser's own count,
 * marked as a preview, until the engine answers for exactly the contour on screen.
 */
export function ComplexExplorer({
  window: win,
  picture,
  initialAnalysis = null,
  initialContour = null,
  busy = false,
  error = null,
  onRun,
  canRun = true,
  pictureStale = false,
}: {
  window: PlaneWindow;
  picture: ComplexPlaneResult | null;
  /** an answer to a contour, integral or residue request the page already holds (a stored card) */
  initialAnalysis?: ComplexPlaneResult | null;
  initialContour?: ContourSpec | null;
  busy?: boolean;
  error?: string | null;
  /** runs the request and returns the engine's answer (null when there is none to show) */
  onRun: (run: ExplorerRun) => Promise<ComplexPlaneResult | null | undefined>;
  canRun?: boolean;
  /** the function, window, values or cut fields changed since this picture was drawn */
  pictureStale?: boolean;
}) {
  const editor = useContourEditor(win, initialContour);
  const [levelLines, setLevelLines] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [laurent, setLaurent] = useState("");
  // the contour the last engine answer was computed for, and the last residue answer
  const [contourAnswer, setContourAnswer] = useState<{
    result: ComplexPlaneResult;
    key: string;
  } | null>(
    initialAnalysis && initialAnalysis.action !== "residue" && initialContour
      ? { result: initialAnalysis, key: JSON.stringify(initialContour) }
      : null,
  );
  const [residueAnswer, setResidueAnswer] = useState<ComplexPlaneResult | null>(
    initialAnalysis?.action === "residue" ? initialAnalysis : null,
  );

  const currentKey = editor.spec ? JSON.stringify(editor.spec) : "";

  const fresh = contourAnswer !== null && contourAnswer.key === currentKey;
  const answer = fresh ? contourAnswer!.result : null;

  // The answer's own points first (its winding numbers index them), then the picture's other marked points, so a
  // marker the integral did not need (a pole outside the contour) does not vanish from the figure.
  const points: ComplexPoint[] = useMemo(() => {
    const own = answer?.points ?? [];
    const drawn = picture?.points ?? [];
    if (own.length === 0) return drawn;
    const near = (a: ComplexPoint, b: ComplexPoint) =>
      Math.hypot(a.re - b.re, a.im - b.im) <= 1e-9 * Math.max(1, Math.hypot(a.re, a.im));
    return [...own, ...drawn.filter((p) => !own.some((q) => near(p, q)))];
  }, [answer, picture]);

  const winding: FigureWinding[] = useMemo(() => {
    if (answer?.winding && answer.winding.length > 0) {
      const byIndex = new Map(answer.winding.map((w) => [w.point_index, w.n]));
      const own = answer.points?.length || points.length;
      return points.slice(0, own).map((_, k) => ({ point_index: k, n: byIndex.get(k) ?? 0 }));
    }
    const pv = editor.figure.previewPath;
    return pv && editor.spec && points.length > 0
      ? previewWinding(pv, editor.figure.closed, points)
      : [];
  }, [answer, points, editor.figure.previewPath, editor.figure.closed, editor.spec]);

  async function run(r: ExplorerRun) {
    const key = currentKey;
    const result = await onRun(r);
    if (!result) return;
    if (r.action === "residue") setResidueAnswer(result);
    else setContourAnswer({ result, key });
  }

  const selectedPoint = selected != null ? points[selected] : undefined;
  const staleAnswer = contourAnswer !== null && !fresh;

  // what the picture says under the figure (minus the legend sentence, which the legend already gives)
  const pictureNotes = [...new Set(picture?.notes ?? [])].filter(
    (n) => !n.startsWith("hue is arg f"),
  );

  return (
    <div className="space-y-4" data-testid="complex-explorer">
      {pictureStale && (
        <p
          role="status"
          className="rounded bg-warn-soft px-3 py-2 text-sm text-warn"
          data-testid="picture-stale"
        >
          Inputs changed — redraw the picture. What is shown below was drawn for the earlier
          function, window or values; the contour answers use the inputs as they are now.
        </p>
      )}
      <div
        className={pictureStale ? "opacity-40 saturate-50 transition-opacity" : ""}
        data-stale={pictureStale ? "true" : "false"}
        data-testid="figure-wrap"
      >
        <ComplexPlaneFigure
          window={win}
          grid={picture?.grid ?? null}
          points={points}
          cuts={picture?.cuts}
          path={answer?.path}
          closed={answer?.closed}
          arrows={answer?.arrows}
          previewPath={editor.figure.previewPath}
          previewArrows={editor.figure.previewArrows}
          winding={winding}
          levelLines={levelLines}
          handles={editor.figure.handles}
          onHandleMove={editor.figure.onHandleMove}
          drawing={editor.figure.drawing}
          onPointSelect={(k) => setSelected((s) => (s === k ? null : k))}
          selectedPoint={selected}
          label={
            picture?.expression_latex
              ? `Domain colouring of ${picture.expression_latex}`
              : undefined
          }
        />
      </div>
      {pictureNotes.length > 0 && (
        <ul className="list-disc pl-5 text-xs text-muted" data-testid="picture-notes">
          {pictureNotes.map((n, k) => (
            <li key={k}>{n}</li>
          ))}
        </ul>
      )}
      <label className="flex items-center gap-2 text-xs text-muted">
        <input
          type="checkbox"
          checked={levelLines}
          onChange={(e) => setLevelLines(e.target.checked)}
        />
        Show level lines of |f|
      </label>

      <ContourEditor controller={editor} disabled={busy} />

      {winding.some((w) => w.preview) && editor.spec && (
        <p className="text-xs text-muted" data-testid="preview-note">
          Winding numbers marked ~ are a preview counted in your browser from the drawn path. The
          engine replaces them when you press Check winding numbers.
        </p>
      )}
      {staleAnswer && (
        <p className="text-xs text-warn" data-testid="stale-note">
          The contour changed since the last answer, so that answer is not shown. Run it again.
        </p>
      )}

      <div className="space-y-3" data-testid="actions">
        <div className="flex flex-wrap items-center gap-2" data-testid="contour-actions">
          <span className="w-full text-xs font-medium text-muted sm:w-auto sm:pr-2">Contour</span>
          <button
            type="button"
            className={BTN}
            disabled={busy || !canRun || !editor.ready || !editor.spec}
            onClick={() => editor.spec && void run({ action: "contour", contour: editor.spec })}
          >
            Check winding numbers
          </button>
          <button
            type="button"
            className={BTN}
            disabled={busy || !canRun || !editor.ready || !editor.spec}
            onClick={() => editor.spec && void run({ action: "integrate", contour: editor.spec })}
          >
            Integrate ∮ f dz
          </button>
        </div>
        <div className="flex flex-wrap items-end gap-2" data-testid="point-actions">
          <span className="w-full text-xs font-medium text-muted sm:w-auto sm:self-center sm:pr-2">
            Point
          </span>
          <span
            className="min-w-0 flex-1 basis-48 pb-1.5 text-xs text-muted sm:self-center sm:pb-0"
            data-testid="selected-point"
          >
            {selectedPoint
              ? `Selected: ${selectedPoint.kind.replace("_", " ")} at ${formatComplex(selectedPoint.re, selectedPoint.im, 4)}`
              : "Click a marked point to find its residue."}
          </span>
          <label className="flex flex-col gap-1 text-xs text-muted">
            Laurent terms (0 to 6, optional)
            <input
              value={laurent}
              inputMode="numeric"
              onChange={(e) => setLaurent(e.target.value)}
              className="w-20 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink"
            />
          </label>
          <button
            type="button"
            className={BTN2}
            disabled={busy || !canRun || !selectedPoint}
            onClick={() => {
              if (!selectedPoint) return;
              const n = Number(laurent);
              void run({
                action: "residue",
                point: [selectedPoint.re, selectedPoint.im],
                ...(laurent.trim() !== "" && Number.isInteger(n) && n >= 0 && n <= 6
                  ? { laurent_order: n }
                  : {}),
              });
            }}
          >
            Residue at point
          </button>
        </div>
      </div>
      {error && (
        <p role="alert" className="text-sm text-bad">
          {error}
        </p>
      )}

      {answer && <ComplexResults result={answer} points={points} hideNotes={pictureNotes} />}
      {residueAnswer && (
        <div className="rounded-lg border border-rule p-3" data-testid="residue-answer">
          <h4 className="mb-2 text-sm font-medium">Residue</h4>
          <ComplexResults result={residueAnswer} points={points} hideNotes={pictureNotes} />
        </div>
      )}
    </div>
  );
}
