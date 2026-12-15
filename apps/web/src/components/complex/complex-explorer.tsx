"use client";

import { useMemo } from "react";
import type {
  ComplexPlaneResult,
  ComplexPoint,
  ContourSpec,
  PlaneWindow,
} from "@/lib/complex-plane-types";
import { formatComplex, previewWinding, samplePreset, previewArrows } from "@/lib/complex-plane";
import type { Handle } from "@/lib/complex-plane";
import { ComplexPlaneFigure, type DrawingProps, type FigureWinding } from "./complex-plane-figure";
import { ComplexResults, ValueLine } from "./complex-results";

export interface ValueAnswer {
  /** the point, as a complex number [re, im] (null when it is known only as text) */
  at: [number, number] | null;
  /** the point as written, shown instead of a rounded number */
  label?: string;
  /** the engine's answer, or null while it is not there */
  result: ComplexPlaneResult | null;
}

export interface ResidueAnswer {
  /** the statement, in words: "at 0 + 1i" */
  label: string;
  result: ComplexPlaneResult;
}

/**
 * The picture and what the engine said about it, as sentences. It has no controls: the workbench passes
 * handles and a drawing surface (the figure's own pointer interaction) and rewrites its text from them;
 * the chat card passes none. Winding numbers are the browser's own count, marked as a preview, until the
 * engine has answered for exactly the contour on screen.
 */
export function ComplexExplorer({
  window: win,
  picture,
  contour = null,
  answer = null,
  residues = [],
  pictureStale = false,
  levelLines = false,
  handles,
  onHandleMove,
  drawing,
  values = [],
  onPick,
}: {
  window: PlaneWindow;
  picture: ComplexPlaneResult | null;
  /** the contour on screen, drawn as a dashed preview until `answer` brings the engine's path */
  contour?: ContourSpec | null;
  /** the engine's answer for exactly that contour */
  answer?: ComplexPlaneResult | null;
  residues?: ResidueAnswer[];
  pictureStale?: boolean;
  levelLines?: boolean;
  handles?: Handle[];
  onHandleMove?: (id: string, re: number, im: number) => void;
  drawing?: DrawingProps;
  /** the values of f asked for at a point (text `value at ...`), answered or not */
  values?: ValueAnswer[];
  /** a plain click on the picture: the workbench writes a `value at` line */
  onPick?: (re: number, im: number, marked?: ComplexPoint) => void;
}) {
  const sampled = useMemo(() => (contour ? samplePreset(contour) : null), [contour]);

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
    return sampled && points.length > 0 ? previewWinding(sampled.path, sampled.closed, points) : [];
  }, [answer, points, sampled]);

  const previewWindingText = winding
    .filter((w) => w.preview && w.n != null)
    .map((w) => {
      const p = points[w.point_index];
      return p ? `${formatComplex(p.re, p.im, 3)}: ${w.n}` : null;
    })
    .filter((t): t is string => t !== null);

  // what the picture says under the figure (minus the legend sentence, which the legend already gives)
  const pictureNotes = [...new Set(picture?.notes ?? [])].filter(
    (n) => !n.startsWith("hue is arg f"),
  );

  return (
    <div className="space-y-4" data-testid="complex-explorer">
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
          previewPath={sampled?.path}
          previewArrows={sampled ? previewArrows(sampled.path) : undefined}
          winding={winding}
          levelLines={levelLines}
          handles={handles ?? []}
          onHandleMove={onHandleMove}
          drawing={drawing}
          onPick={onPick}
          picked={values.flatMap((v) => (v.at ? [v.at] : []))}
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
      {previewWindingText.length > 0 && !answer && (
        <p className="text-sm text-muted" data-testid="preview-note">
          Winding numbers counted in your browser from the drawn path (a preview, not checked by the
          engine): {previewWindingText.join("; ")}.
        </p>
      )}

      {answer && <ComplexResults result={answer} points={points} hideNotes={pictureNotes} />}
      {values.map((v, k) => (
        <ValueLine key={`v${k}`} at={v.at} label={v.label} result={v.result} />
      ))}
      {residues.map((r, k) => (
        <div key={k} className="space-y-2" data-testid="residue-answer">
          <h4 className="text-sm font-medium">Residue {r.label}</h4>
          <ComplexResults result={r.result} points={points} hideNotes={pictureNotes} />
        </div>
      ))}
    </div>
  );
}
