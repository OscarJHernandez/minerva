"use client";

import { useRef, useState } from "react";
import { CopyMath as Formula } from "@/components/copyable-math";
import type { ExcludedReason, PlotCurve, PlotResult } from "@/lib/plot-types";
import {
  curvePoints,
  downloadPng,
  downloadText,
  formatProbability,
  formatValue,
  plotCsv,
  serializeSvg,
} from "@/lib/plot-export";
import { plotView } from "@/lib/plot-view";
import { ContourFigure } from "./contour-figure";
import { LinePlot, seriesColor, type PlotSeries } from "./chat/line-plot";

/** The first rows of each curve in the accessible table (the CSV has all of them). */
export const TABLE_ROWS = 200;
const LISTED_GAPS = 20;

export const EXCLUDED_TEXT: Record<ExcludedReason, string> = {
  pole: "a pole: the curve is unbounded next to it, so it is not joined across",
  undefined:
    "the expression is undefined here (it is bounded on both sides): the curve is not joined across",
  non_real: "the value is not a real number here",
  evaluators_disagree:
    "two independent evaluations disagreed here, so no value is drawn (a gap, not a guess)",
};

/** A curve's name in the legend: its label, or a plain name when the label is the formula itself. */
function legendName(curve: PlotCurve, index: number): string {
  return curve.label === curve.latex || curve.label === "" ? `curve ${index + 1}` : curve.label;
}

function uniqueNames(curves: PlotCurve[]): string[] {
  const seen = new Map<string, number>();
  return curves.map((c, i) => {
    const base = legendName(c, i);
    const n = (seen.get(base) ?? 0) + 1;
    seen.set(base, n);
    return n === 1 ? base : `${base} (${n})`;
  });
}

/**
 * The drawing of a plot result and what has to be said next to it, shared by the chat card and the workbench.
 * Everything shown is a sample the engine took: a gap is drawn as a gap (a pole as a dashed line, another
 * point as an open circle on the axis) and listed with its reason; a window Minerva chose says so and says
 * how much probability lies outside it; and the picture is never called a proof.
 */
export function PlotFigure({ result }: { result: PlotResult }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [pngFailed, setPngFailed] = useState(false);
  const curves = result.curves;
  if (result.contour_view && (result.contours ?? []).length > 0) {
    return <ContourFigure result={result} />;
  }
  if (curves.length === 0) return null;
  const names = uniqueNames(curves);
  const view = plotView(curves);
  const series: PlotSeries[] = curves.map((c, i) => ({
    label: names[i] ?? `curve ${i + 1}`,
    x: [],
    y: [],
    segments: c.kind === "mass" ? [] : c.segments,
    hover: curvePoints(c),
  }));
  const gaps = curves.flatMap((c, i) => c.excluded.map((e) => ({ ...e, curve: names[i] ?? "" })));
  const chosen = curves.filter((c) => c.window_chosen_by_engine);
  const unfinished = curves.some((c) => !c.refinement_complete);
  const premises = Array.from(new Set(curves.flatMap((c) => c.premises)));
  const named = curves.map((c, i) => ({ curve: c, name: names[i] ?? "" }));

  return (
    <div className="mt-3" data-testid="plot-figure">
      <LinePlot
        series={series}
        xLabel={curves[0]?.variable ?? "x"}
        yLabel={curves.every((c) => c.kind === "function") ? "value" : "probability"}
        label={`Plot of ${names.join(", ")} on [${formatValue(view.xDomain[0])}, ${formatValue(view.xDomain[1])}]`}
        xDomain={view.xDomain}
        yDomain={view.yDomain}
        svgRef={svgRef}
        interactive
        overlay={(g) => (
          <g data-testid="plot-marks">
            {curves.map((c, i) =>
              c.kind === "mass"
                ? c.mass.map(([k, p]) => (
                    <g key={`m${i}-${k}`}>
                      <line
                        x1={g.px(k)}
                        x2={g.px(k)}
                        y1={g.py(0)}
                        y2={g.py(p)}
                        stroke={seriesColor(i)}
                        strokeWidth={3}
                        data-testid="mass-bar"
                      />
                      <title>{`${k}: ${formatValue(p)}`}</title>
                    </g>
                  ))
                : null,
            )}
            {gaps
              .filter((e) => e.x >= g.xDomain[0] && e.x <= g.xDomain[1])
              .map((e, i) =>
                e.reason === "pole" ? (
                  <line
                    key={`g${i}`}
                    data-testid="pole-mark"
                    x1={g.px(e.x)}
                    x2={g.px(e.x)}
                    y1={g.top}
                    y2={g.bottom}
                    stroke="var(--warn)"
                    strokeWidth={1.2}
                    strokeDasharray="5 4"
                  >
                    <title>{`x = ${formatValue(e.x)}: pole`}</title>
                  </line>
                ) : (
                  <circle
                    key={`g${i}`}
                    data-testid="gap-mark"
                    cx={g.px(e.x)}
                    cy={g.bottom}
                    r={4}
                    fill="none"
                    stroke="var(--warn)"
                    strokeWidth={1.5}
                  >
                    <title>{`x = ${formatValue(e.x)}: ${e.reason.replace("_", " ")}`}</title>
                  </circle>
                ),
              )}
          </g>
        )}
      />

      <ul className="mt-2 space-y-1 text-xs text-muted" data-testid="curve-list">
        {named.map(({ curve, name }) => (
          <li key={name} className="min-w-0">
            <span className="font-medium">{name}</span>
            {" · "}
            {curve.kind === "function"
              ? "function"
              : curve.kind === "density"
                ? "density"
                : "mass function"}{" "}
            on [{formatValue(curve.lower)}, {formatValue(curve.upper)}] · {curve.points} samples
            {curve.label === curve.latex && curve.latex && (
              <span className="ml-1 inline-block max-w-full overflow-x-auto align-middle">
                <Formula latex={curve.latex} />
              </span>
            )}
          </li>
        ))}
      </ul>

      {chosen.length > 0 && (
        <p className="mt-2 text-sm" data-testid="chosen-window">
          Window chosen by Minerva; probability outside:{" "}
          {chosen
            .map((c) => (c.tail_mass === null ? "not reported" : formatProbability(c.tail_mass)))
            .join(", ")}
          .
        </p>
      )}

      {unfinished && (
        <p className="mt-2 text-sm text-warn" data-testid="unfinished">
          Refinement stopped at its limits: detail between neighbouring samples may be missing.
        </p>
      )}

      {view.clipped && (
        <p className="mt-2 text-sm text-muted" data-testid="clipped">
          Next to a pole the curve is unbounded: the view is cut at the edge of the plot.
        </p>
      )}

      {premises.length > 0 && (
        <div
          className="mt-3 rounded border border-rule bg-sunk px-3 py-2 text-sm"
          data-testid="premises"
        >
          <div className="text-xs uppercase tracking-wide text-muted">
            Holds only given (Minerva does not check these)
          </div>
          <ul className="mt-1 list-disc pl-5">
            {premises.map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      )}

      {gaps.length > 0 && (
        <div className="mt-3" data-testid="excluded">
          <div className="text-xs uppercase tracking-wide text-muted">
            Points the curve does not pass through
          </div>
          <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm">
            {gaps.slice(0, LISTED_GAPS).map((e, i) => (
              <li key={`${i}-${e.x}`}>
                {named.length > 1 ? `${e.curve}: ` : ""}x = {formatValue(e.x)}:{" "}
                {EXCLUDED_TEXT[e.reason]}
              </li>
            ))}
          </ul>
          {gaps.length > LISTED_GAPS && (
            <p className="mt-1 text-xs text-muted">and {gaps.length - LISTED_GAPS} more.</p>
          )}
        </div>
      )}

      <p className="mt-3 text-xs text-muted" data-testid="not-a-proof">
        A plot shows samples; it is not a proof and says nothing between or beyond them.
      </p>

      <div className="mt-2 flex flex-wrap gap-2">
        <button
          type="button"
          className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
          onClick={() => downloadText("minerva-plot.csv", plotCsv(result), "text/csv")}
        >
          Download CSV
        </button>
        <button
          type="button"
          className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
          onClick={() => {
            if (svgRef.current) {
              downloadText("minerva-plot.svg", serializeSvg(svgRef.current), "image/svg+xml");
            }
          }}
        >
          Download SVG
        </button>
        <button
          type="button"
          className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
          onClick={() => {
            if (svgRef.current) {
              void downloadPng("minerva-plot.png", svgRef.current).then((ok) => setPngFailed(!ok));
            }
          }}
        >
          Download PNG
        </button>
      </div>
      {pngFailed && (
        <p className="mt-1 text-xs text-bad" role="status">
          This browser could not make a PNG; the SVG and CSV downloads still work.
        </p>
      )}

      <details className="mt-3 text-sm" data-testid="plot-data">
        <summary className="cursor-pointer">Data table (the samples behind the drawing)</summary>
        {named.map(({ curve, name }) => {
          const points = curvePoints(curve);
          return (
            <div key={name} className="mt-2 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <caption className="pb-1 text-left text-muted">
                  {name}: {points.length} points
                  {points.length > TABLE_ROWS ? `, first ${TABLE_ROWS} shown` : ""}
                </caption>
                <thead>
                  <tr>
                    <th scope="col" className="pr-4 font-medium">
                      {curve.variable}
                    </th>
                    <th scope="col" className="font-medium">
                      {curve.kind === "function" ? "value" : "probability"}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {points.slice(0, TABLE_ROWS).map(([x, y], i) => (
                    <tr key={i}>
                      <td className="pr-4 font-mono">{formatValue(x)}</td>
                      <td className="font-mono">{formatValue(y)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        })}
      </details>
    </div>
  );
}
