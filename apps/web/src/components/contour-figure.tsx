"use client";

import { useId, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { ZoomControls } from "@/components/plot-controls";
import { gridValueAt, scaleDomain, panDomain } from "@/lib/plot-viewport";
import type { Contour, PlotResult } from "@/lib/plot-types";
import {
  contourCsv,
  downloadPng,
  downloadText,
  formatProbability,
  formatValue,
  serializeSvg,
} from "@/lib/plot-export";
import { formatTick, niceTicks, seriesColor } from "./chat/line-plot";

const W = 520;
const M = { l: 52, r: 14, t: 12, b: 40 };
const MAX_PLOT_HEIGHT = 520;

/** A probability as the user wrote it, trimmed: `0.9`, `1/2`. */
function pText(c: Contour): string {
  return c.probability_text || String(c.probability);
}

function direction(d: [number, number]): string {
  return `(${formatValue(d[0])}, ${formatValue(d[1])})`;
}

/**
 * Contours of a bivariate Normal over a heatmap of its density. The x and y scales are equal, so an ellipse is
 * not distorted. The heatmap is the accent token at an opacity proportional to the density; each contour is
 * a closed path in a series colour, labelled with the probability it encloses, with its two axes as thin lines.
 * Everything drawn is what the engine returned after its independent checks passed.
 */
export function ContourFigure({ result }: { result: PlotResult }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const clipId = useId();
  const [zoom, setZoom] = useState<{ x: [number, number]; y: [number, number] } | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [pngFailed, setPngFailed] = useState(false);
  const view = result.contour_view;
  const contours = result.contours ?? [];
  if (!view || contours.length === 0) return null;
  const bxr = view.x_upper - view.x_lower;
  const byr = view.y_upper - view.y_lower;
  // the box keeps the shape of the window the engine returned; zooming scales both axes by one factor
  const baseScale = Math.min((W - M.l - M.r) / bxr, MAX_PLOT_HEIGHT / byr);
  const pw = baseScale * bxr;
  const ph = baseScale * byr;
  const [vx0, vx1] = zoom ? zoom.x : [view.x_lower, view.x_upper];
  const [vy0, vy1] = zoom ? zoom.y : [view.y_lower, view.y_upper];
  // equal scale on both axes: one factor for x and y
  const scale = pw / (vx1 - vx0);
  const H = ph + M.t + M.b;
  const px = (x: number) => M.l + (x - vx0) * scale;
  const py = (y: number) => M.t + ph - (y - vy0) * scale;
  const zoomBy = (f: number) =>
    setZoom({ x: scaleDomain([vx0, vx1], f), y: scaleDomain([vy0, vy1], f) });
  const toData = (e: PointerEvent<SVGSVGElement>): [number, number] | null => {
    const el = svgRef.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return null;
    const sx = ((e.clientX - r.left) / r.width) * W;
    const sy = ((e.clientY - r.top) / r.height) * H;
    if (sx < M.l || sx > M.l + pw || sy < M.t || sy > M.t + ph) return null;
    return [vx0 + (sx - M.l) / scale, vy0 + (M.t + ph - sy) / scale];
  };
  const step = (dx: number, dy: number) => {
    const c = cursor ?? view.mean;
    const nx = c[0] + dx * (vx1 - vx0) * 0.05;
    const ny = c[1] + dy * (vy1 - vy0) * 0.05;
    if (nx >= vx0 && nx <= vx1 && ny >= vy0 && ny <= vy1) setCursor([nx, ny]);
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    const k = e.key;
    if (k === "+" || k === "=") zoomBy(0.5);
    else if (k === "-" || k === "_") zoomBy(2);
    else if (k === "0" || k === "Escape") {
      setZoom(null);
      setCursor(null);
    } else if (k === "ArrowLeft") step(-1, 0);
    else if (k === "ArrowRight") step(1, 0);
    else if (k === "ArrowUp") step(0, 1);
    else if (k === "ArrowDown") step(0, -1);
    else if (k === "PageUp" && zoom) setZoom({ x: zoom.x, y: panDomain(zoom.y, 0.2) });
    else if (k === "PageDown" && zoom) setZoom({ x: zoom.x, y: panDomain(zoom.y, -0.2) });
    else return;
    e.preventDefault();
  };
  const hit = cursor
    ? gridValueAt(view.grid.x, view.grid.y, view.grid.values, cursor[0], cursor[1])
    : null;
  const { x: gx, y: gy, values, max_value: peak } = view.grid;
  const cw = gx.length > 1 ? (gx[1]! - gx[0]!) * scale : 1;
  const ch = gy.length > 1 ? (gy[1]! - gy[0]!) * scale : 1;
  const label = `Contours of a bivariate Normal enclosing ${contours.map(pText).join(", ")}`;

  return (
    <div className="mt-3" data-testid="plot-figure">
      <figure className="mt-2">
        <div className="max-w-[640px] overflow-x-auto rounded has-[svg:focus-visible]:outline-2 has-[svg:focus-visible]:-outline-offset-2 has-[svg:focus-visible]:outline-accent">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${W} ${H}`}
            role="img"
            aria-label={label}
            className="w-full text-muted outline-none"
            style={{ minWidth: 340, maxWidth: 640 }}
            data-testid="contour-svg"
            tabIndex={0}
            onKeyDown={onKey}
            onPointerMove={(e) => setCursor(toData(e) ?? cursor)}
            onPointerDown={(e) => setCursor(toData(e) ?? cursor)}
          >
            <title>{label}</title>
            <clipPath id={clipId}>
              <rect x={M.l} y={M.t} width={pw} height={ph} />
            </clipPath>
            <g clipPath={`url(#${clipId})`}>
              <g data-testid="heatmap">
                {values.flatMap((row, j) =>
                  row.map((v, i) => {
                    const opacity = peak > 0 ? Math.min(1, v / peak) * 0.8 : 0;
                    if (opacity < 0.01) return null;
                    return (
                      // exact cells: semi-transparent cells that overlap are drawn twice, darker, as a mesh
                      <rect
                        key={`${i}-${j}`}
                        x={px(gx[i]!) - cw / 2}
                        y={py(gy[j]!) - ch / 2}
                        width={cw}
                        height={ch}
                        fill="var(--accent)"
                        fillOpacity={opacity}
                        shapeRendering="crispEdges"
                      />
                    );
                  }),
                )}
              </g>
              {contours.map((c, k) => (
                <g key={pText(c)}>
                  {c.axes.map((a, m) => (
                    <line
                      key={m}
                      data-testid="contour-axis"
                      x1={px(view.mean[0] - a.half_length * a.direction[0])}
                      y1={py(view.mean[1] - a.half_length * a.direction[1])}
                      x2={px(view.mean[0] + a.half_length * a.direction[0])}
                      y2={py(view.mean[1] + a.half_length * a.direction[1])}
                      stroke={seriesColor(k)}
                      strokeWidth={0.8}
                      strokeDasharray="3 3"
                    />
                  ))}
                  <path
                    data-testid="contour-path"
                    d={
                      c.polyline
                        .map(
                          ([x, y], n) =>
                            `${n === 0 ? "M" : "L"}${px(x).toFixed(1)} ${py(y).toFixed(1)}`,
                        )
                        .join(" ") + " Z"
                    }
                    fill="none"
                    stroke={seriesColor(k)}
                    strokeWidth={2}
                    strokeLinejoin="round"
                  />
                </g>
              ))}
            </g>
            {niceTicks(vy0, vy1).map((v) => (
              <g key={`y${v}`}>
                <line x1={M.l - 4} x2={M.l} y1={py(v)} y2={py(v)} stroke="currentColor" />
                <text
                  x={M.l - 6}
                  y={py(v) + 4.5}
                  textAnchor="end"
                  fontSize="13"
                  fill="currentColor"
                >
                  {formatTick(v)}
                </text>
              </g>
            ))}
            {niceTicks(vx0, vx1).map((v) => (
              <g key={`x${v}`}>
                <line x1={px(v)} x2={px(v)} y1={M.t + ph} y2={M.t + ph + 4} stroke="currentColor" />
                <text
                  x={px(v)}
                  y={M.t + ph + 18}
                  textAnchor="middle"
                  fontSize="13"
                  fill="currentColor"
                >
                  {formatTick(v)}
                </text>
              </g>
            ))}
            <rect x={M.l} y={M.t} width={pw} height={ph} fill="none" stroke="currentColor" />
            <text x={M.l + pw / 2} y={H - 5} textAnchor="middle" fontSize="13" fill="currentColor">
              x
            </text>
            <text
              x={12}
              y={M.t + ph / 2}
              textAnchor="middle"
              fontSize="13"
              fill="currentColor"
              transform={`rotate(-90 12 ${M.t + ph / 2})`}
            >
              y
            </text>
            {cursor && (
              <g data-testid="contour-cursor">
                <path
                  d={`M${px(cursor[0]) - 6} ${py(cursor[1])}h12M${px(cursor[0])} ${py(cursor[1]) - 6}v12`}
                  stroke="var(--accent)"
                  strokeWidth={1.5}
                />
              </g>
            )}
            {/* the mean, and the probability each contour encloses at the end of its major axis */}
            <path
              d={`M${px(view.mean[0]) - 4} ${py(view.mean[1])}h8M${px(view.mean[0])} ${py(view.mean[1]) - 4}v8`}
              stroke="currentColor"
              strokeWidth={1.5}
            />
            {contours.map((c, k) => {
              const a = c.axes[0];
              if (!a) return null;
              const x = px(view.mean[0] + a.half_length * a.direction[0]);
              const y = py(view.mean[1] + a.half_length * a.direction[1]);
              return (
                <text
                  key={`l${pText(c)}`}
                  data-testid="contour-label"
                  x={Math.min(Math.max(x + 4, M.l + 2), M.l + pw - 34)}
                  y={Math.min(Math.max(y - 4, M.t + 12), M.t + ph - 2)}
                  fontSize="12"
                  fontWeight={600}
                  fill={seriesColor(k)}
                  stroke="var(--paper-raised)"
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  {`p = ${pText(c)}`}
                </text>
              );
            })}
          </svg>
        </div>
        <figcaption className="mt-1 flex flex-wrap items-center gap-2 text-xs text-muted">
          <span>Density</span>
          <span
            aria-hidden="true"
            className="inline-block h-2 w-20 rounded border border-rule"
            style={{ background: "linear-gradient(to right, transparent, var(--accent))" }}
          />
          <span>0 to {formatValue(peak)}</span>
        </figcaption>
      </figure>

      <ZoomControls
        onIn={() => zoomBy(0.5)}
        onOut={() => zoomBy(2)}
        onReset={() => setZoom(null)}
        zoomed={zoom !== null}
      />
      <p className="mt-1 min-h-5 text-xs" aria-live="polite" data-testid="plot-readout">
        {hit
          ? `Grid cell at x = ${formatValue(hit.x)}, y = ${formatValue(hit.y)}: density ${formatValue(hit.value)} (the engine's grid value, not an interpolation)`
          : "Hover, tap or focus the plot and use the arrow keys to read the density."}
      </p>

      <ul className="mt-2 space-y-1 text-sm" data-testid="contour-list" aria-label="Contours">
        {contours.map((c, k) => (
          <li key={pText(c)} className="min-w-0">
            <span className="font-medium" style={{ color: seriesColor(k) }}>
              p = {pText(c)}
            </span>
            {": "}
            encloses probability {c.probability_text} (Q = {formatValue(c.c)}); probability outside
            it {formatProbability(Math.exp(-c.c / 2))}; density level {formatValue(c.level)};
            half-lengths{" "}
            {c.axes
              .map((a) => `${formatValue(a.half_length)} along ${direction(a.direction)}`)
              .join(" and ")}
            .
          </li>
        ))}
      </ul>

      {view.window_chosen_by_engine && (
        <p className="mt-2 text-sm" data-testid="chosen-window">
          Window chosen by Minerva: it holds the largest contour with a margin.
        </p>
      )}

      <ul className="mt-2 list-disc pl-5 text-xs text-muted" data-testid="contour-checks">
        {view.checks.map((c) => (
          <li key={c.kind} className={c.passed ? "" : "text-bad"}>
            {c.kind.replace("_", " ")}: {c.passed ? "passed" : "FAILED"} ({c.method})
          </li>
        ))}
      </ul>

      <p className="mt-3 text-xs text-muted" data-testid="not-a-proof">
        A plot shows samples; it is not a proof. The contours are checked against the exact ellipse.
      </p>

      <div className="mt-2 flex flex-wrap gap-2">
        <button
          type="button"
          className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
          onClick={() => downloadText("minerva-contours.csv", contourCsv(result), "text/csv")}
        >
          Download CSV
        </button>
        <button
          type="button"
          className="rounded border border-rule bg-raised px-3 py-1.5 text-sm hover:bg-sunk"
          onClick={() => {
            if (svgRef.current) {
              downloadText("minerva-contours.svg", serializeSvg(svgRef.current), "image/svg+xml");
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
              void downloadPng("minerva-contours.png", svgRef.current).then((ok) =>
                setPngFailed(!ok),
              );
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
    </div>
  );
}
