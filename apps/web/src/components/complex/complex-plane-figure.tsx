"use client";

import { useEffect, useId, useMemo, useRef, useState } from "react";
import type {
  ComplexCut,
  ComplexGrid,
  ComplexPoint,
  ContourArrow,
  PlaneWindow,
  PointKind,
  Pt,
} from "@/lib/complex-plane-types";
import {
  arrowsAlong,
  decodeB64,
  formatComplex,
  formatNumber,
  magnitudeFromByte,
  niceTicks,
  toPlane,
  toPx,
  type Handle,
  type View,
} from "@/lib/complex-plane";
import { DomainColouring } from "./domain-colouring";

const PLOT_W = 600;
/** The smallest size, in rendered pixels, that tick labels and axis titles are drawn at. */
const MIN_FONT_PX = 10.5;

/** A click this close (in plot pixels) to a marker reads the marked point, not the pixel beside it. */
export const SNAP_PX = 7;

export interface FigureWinding {
  point_index: number;
  n: number | null;
  /** true while the number is the browser's own count, not yet the engine's */
  preview?: boolean;
}

export interface DrawingProps {
  active: boolean;
  /** the vertices so far, drawn as a polyline with dots */
  points: Pt[];
  closed: boolean;
  onClick: (re: number, im: number) => void;
  onStroke: (points: Pt[]) => void;
  /** called when a click lands on the first vertex of an open path of at least three */
  onClose: () => void;
}

export interface ComplexPlaneFigureProps {
  window: PlaneWindow;
  grid?: ComplexGrid | null;
  points?: ComplexPoint[];
  cuts?: ComplexCut[];
  /** the engine's sampled contour */
  path?: Pt[];
  closed?: boolean;
  arrows?: ContourArrow[];
  /** the contour the browser draws while the user edits (dashed); hidden when `path` is given */
  previewPath?: Pt[];
  previewArrows?: ContourArrow[];
  winding?: FigureWinding[];
  levelLines?: boolean;
  handles?: Handle[];
  onHandleMove?: (id: string, re: number, im: number) => void;
  drawing?: DrawingProps;
  /**
   * a plain click on the picture (not drawing, not on a handle): the point of the plane under the pointer, or,
   * when the click lands within a few pixels of a marked point, that point as the engine located it
   */
  onPick?: (re: number, im: number, marked?: ComplexPoint) => void;
  /** points whose value was asked for with a click, drawn as small crosses */
  picked?: Pt[];
  /** makes the markers selectable (for "residue at this point") */
  onPointSelect?: (index: number) => void;
  selectedPoint?: number | null;
  label?: string;
}

const MARK_NAMES: Record<PointKind, string> = {
  pole: "pole",
  zero: "zero",
  essential: "essential singularity",
  branch_point: "branch point",
  given: "point you gave",
};

function Marker({ kind, x, y }: { kind: PointKind; x: number; y: number }) {
  const s = 5.5;
  let d: string;
  switch (kind) {
    case "pole":
      d = `M${x - s} ${y - s}L${x + s} ${y + s}M${x - s} ${y + s}L${x + s} ${y - s}`;
      break;
    case "zero":
      d = `M${x - s} ${y}a${s} ${s} 0 1 0 ${2 * s} 0a${s} ${s} 0 1 0 ${-2 * s} 0`;
      break;
    case "essential":
      d = `M${x - s} ${y}L${x + s} ${y}M${x} ${y - s}L${x} ${y + s}M${x - 4} ${y - 4}L${x + 4} ${y + 4}M${x - 4} ${y + 4}L${x + 4} ${y - 4}`;
      break;
    case "given":
      d = `M${x - 3} ${y}a3 3 0 1 0 6 0a3 3 0 1 0 -6 0`;
      break;
    case "branch_point":
      d = `M${x} ${y - s - 1}L${x + s + 1} ${y}L${x} ${y + s + 1}L${x - s - 1} ${y}Z`;
      break;
  }
  return (
    <>
      <path d={d} fill="none" stroke="var(--paper)" strokeWidth={4.2} strokeLinejoin="round" />
      <path
        d={d}
        fill={kind === "branch_point" ? "var(--paper)" : kind === "given" ? "var(--ink)" : "none"}
        stroke="var(--ink)"
        strokeWidth={1.8}
        strokeLinejoin="round"
      />
    </>
  );
}

function polyline(path: Pt[], view: View): string {
  return path
    .map((p, k) => {
      const [x, y] = toPx(view, p[0], p[1]);
      return `${k === 0 ? "M" : "L"}${x.toFixed(1)} ${y.toFixed(1)}`;
    })
    .join("");
}

function Arrow({ view, a }: { view: View; a: ContourArrow }) {
  const [x, y] = toPx(view, a.at[0], a.at[1]);
  const ang = (Math.atan2(-a.dir[1], a.dir[0]) * 180) / Math.PI;
  // white with a dark outline: readable on every hue and lightness of the colouring, in both themes
  return (
    <g transform={`translate(${x} ${y}) rotate(${ang})`} data-testid="contour-arrow">
      <path
        d="M9 0L-6.5 -7L-6.5 7Z"
        fill="#fff"
        stroke="#111"
        strokeWidth={1.7}
        strokeLinejoin="round"
      />
    </g>
  );
}

interface Readout {
  re: number;
  im: number;
  phase: number | null;
  /** |f| from the byte (null: too large to say, or no grid) */
  abs: number | null;
  level: number | null;
  undef: boolean;
}

/**
 * The picture: a domain colouring on a canvas under an SVG with axes, ticks, singular points and zeros,
 * branch cuts, the contour with arrows and the winding numbers beside the points. It also carries the
 * pointer work of the contour editor (handles to drag, a surface to draw on). Everything here is samples
 * the engine took or a preview the browser drew; none of it is evidence.
 */
export function ComplexPlaneFigure(props: ComplexPlaneFigureProps) {
  const { window: win, grid, points = [], cuts = [], handles = [], drawing } = props;
  const clipId = useId();
  const svgRef = useRef<SVGSVGElement>(null);
  const drag = useRef<string | null>(null);
  /** where the drag started, in screen pixels, and whether it has moved: a click on a handle is not a drag */
  const dragStart = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  /**
   * The plot's place on screen when a gesture starts. A drag or a stroke rewrites the text, and the page can
   * reflow under the pointer while it is read (a line of text above the picture appears or goes); reading every
   * move against the place the gesture started on keeps the point under the pointer where the hand put it.
   */
  const gestureRect = useRef<DOMRect | null>(null);
  const stroke = useRef<{ pts: Pt[]; px: Pt[]; travel: number } | null>(null);
  const [liveStroke, setLiveStroke] = useState<Pt[]>([]);
  const [hover, setHover] = useState<Readout | null>(null);
  const [focusId, setFocusId] = useState<string | null>(null);

  const wrapRef = useRef<HTMLDivElement>(null);
  const [cw, setCw] = useState(0);
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    setCw(el.getBoundingClientRect().width);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setCw(el.getBoundingClientRect().width));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // text is sized in drawing units so that it renders at least MIN_FONT_PX: on a phone the figure is scaled down
  let fk = 1;
  for (let i = 0; i < 3 && cw > 0; i++) {
    const rendered = cw / (PLOT_W + (60 + 12) * fk);
    fk = Math.max(1, Math.min(2.4, MIN_FONT_PX / 11 / rendered));
  }
  const fs = 11 * fk;
  const M = { l: 62 * fk, t: 10 * fk, r: 12 * fk, b: 40 * fk };
  const spanRe = win.re[1] - win.re[0];
  const spanIm = win.im[1] - win.im[0];
  const plotH = Math.min(900, Math.max(150, (PLOT_W * spanIm) / spanRe));
  const VW = PLOT_W + M.l + M.r;
  const VH = plotH + M.t + M.b;
  const view: View = { window: win, width: PLOT_W, height: plotH };

  const bytes = useMemo(
    () =>
      grid
        ? {
            phase: decodeB64(grid.phase_b64),
            mag: decodeB64(grid.magnitude_b64),
            undef: decodeB64(grid.undefined_b64),
          }
        : null,
    [grid],
  );

  /** Pointer position in plot pixels (the SVG may be scaled by CSS). */
  function plotPx(e: { clientX: number; clientY: number }): Pt {
    const rect = gestureRect.current ?? svgRef.current?.getBoundingClientRect();
    const sx = rect && rect.width > 0 ? VW / rect.width : 1;
    const sy = rect && rect.height > 0 ? VH / rect.height : 1;
    return [(e.clientX - (rect?.left ?? 0)) * sx - M.l, (e.clientY - (rect?.top ?? 0)) * sy - M.t];
  }

  function readoutAt(re: number, im: number): Readout | null {
    if (!grid || !bytes) return { re, im, phase: null, abs: null, level: null, undef: false };
    const col = Math.floor(((re - grid.re[0]) / (grid.re[1] - grid.re[0])) * grid.width);
    const row = Math.floor(((grid.im[1] - im) / (grid.im[1] - grid.im[0])) * grid.height);
    if (col < 0 || row < 0 || col >= grid.width || row >= grid.height) return null;
    const k = row * grid.width + col;
    if (bytes.undef[k]) return { re, im, phase: null, abs: null, level: null, undef: true };
    return {
      re,
      im,
      phase: ((bytes.phase[k] ?? 0) / 255) * 2 * Math.PI - Math.PI,
      abs: magnitudeFromByte(bytes.mag[k] ?? 0),
      level: (bytes.mag[k] ?? 0) / 255,
      undef: false,
    };
  }

  function onSvgMove(e: React.PointerEvent) {
    if (drag.current || stroke.current) return;
    const [x, y] = plotPx(e);
    if (x < 0 || y < 0 || x > PLOT_W || y > plotH) return setHover(null);
    const [re, im] = toPlane(view, x, y);
    setHover(readoutAt(re, im));
  }

  /* ---- handles ---- */
  function startDrag(e: React.PointerEvent, id: string) {
    e.stopPropagation();
    drag.current = id;
    dragStart.current = { x: e.clientX, y: e.clientY, moved: false };
    gestureRect.current = svgRef.current?.getBoundingClientRect() ?? null;
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  }
  function moveDrag(e: React.PointerEvent) {
    const id = drag.current;
    if (!id) return;
    const s = dragStart.current;
    if (s && !s.moved) {
      if (Math.hypot(e.clientX - s.x, e.clientY - s.y) < 3) return;
      s.moved = true;
    }
    const [x, y] = plotPx(e);
    const [re, im] = toPlane(
      view,
      Math.max(0, Math.min(PLOT_W, x)),
      Math.max(0, Math.min(plotH, y)),
    );
    props.onHandleMove?.(id, re, im);
  }
  function endDrag(e: React.PointerEvent) {
    const id = drag.current;
    if (!id) return;
    const moved = dragStart.current?.moved ?? true;
    drag.current = null;
    dragStart.current = null;
    gestureRect.current = null;
    (e.currentTarget as Element).releasePointerCapture?.(e.pointerId);
    // a click on the first corner of an open path of at least three closes it (the handle sits over the
    // drawing surface, so the surface never sees that click)
    if (
      !moved &&
      e.type === "pointerup" &&
      id === "v0" &&
      drawing?.active &&
      !drawing.closed &&
      drawing.points.length >= 3
    ) {
      drawing.onClose();
    }
  }
  function keyMove(e: React.KeyboardEvent, h: Handle) {
    const step = Math.min(spanRe, spanIm) / (e.shiftKey ? 10 : e.altKey ? 500 : 100);
    const d: Record<string, Pt> = {
      ArrowLeft: [-step, 0],
      ArrowRight: [step, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    };
    const v = d[e.key];
    if (!v) return;
    e.preventDefault();
    props.onHandleMove?.(
      h.id,
      Number((h.re + v[0]).toPrecision(10)),
      Number((h.im + v[1]).toPrecision(10)),
    );
  }

  /* ---- drawing ---- */
  function startStroke(e: React.PointerEvent) {
    if (!drawing?.active) return;
    gestureRect.current = svgRef.current?.getBoundingClientRect() ?? null;
    const [x, y] = plotPx(e);
    stroke.current = { pts: [toPlane(view, x, y)], px: [[x, y]], travel: 0 };
    setLiveStroke([]);
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  }
  function moveStroke(e: React.PointerEvent) {
    const s = stroke.current;
    if (!s) return;
    const [x, y] = plotPx(e);
    const last = s.px[s.px.length - 1]!;
    const d = Math.hypot(x - last[0], y - last[1]);
    if (d < 2) return;
    s.travel += d;
    s.px.push([x, y]);
    s.pts.push(toPlane(view, x, y));
    if (s.travel >= 5) setLiveStroke(s.pts.slice());
  }
  function pick(e: React.MouseEvent) {
    if (!props.onPick) return;
    const [x, y] = plotPx(e);
    if (x < 0 || y < 0 || x > PLOT_W || y > plotH) return;
    let near: ComplexPoint | undefined;
    let best = SNAP_PX;
    for (const p of props.points ?? []) {
      const [px, py] = toPx(view, p.re, p.im);
      const d = Math.hypot(px - x, py - y);
      if (d <= best) {
        best = d;
        near = p;
      }
    }
    if (near) {
      props.onPick(near.re, near.im, near);
      return;
    }
    const [re, im] = toPlane(view, x, y);
    props.onPick(re, im);
  }
  function endStroke(e: React.PointerEvent) {
    const s = stroke.current;
    if (!s || !drawing) return;
    stroke.current = null;
    gestureRect.current = null;
    setLiveStroke([]);
    (e.currentTarget as Element).releasePointerCapture?.(e.pointerId);
    if (s.travel < 5) {
      const [x, y] = s.px[0]!;
      const first = drawing.points[0];
      if (first && !drawing.closed && drawing.points.length >= 3) {
        const [fx, fy] = toPx(view, first[0], first[1]);
        if (Math.hypot(fx - x, fy - y) <= 12) return drawing.onClose();
      }
      const [re, im] = toPlane(view, x, y);
      drawing.onClick(re, im);
    } else {
      drawing.onStroke(s.pts);
    }
  }

  const ticksRe = niceTicks(win.re[0], win.re[1], 6);
  const ticksIm = niceTicks(win.im[0], win.im[1], Math.max(3, Math.round(plotH / 90)));
  const origin = toPx(view, 0, 0);
  const showPath = props.path && props.path.length > 1;
  const pathHeads = useMemo(
    () => (props.path ? arrowsAlong(props.path, props.closed === false ? 3 : 4) : []),
    [props.path, props.closed],
  );
  const previewHeads = useMemo(
    () => (props.previewPath ? arrowsAlong(props.previewPath, 4) : []),
    [props.previewPath],
  );
  const windingBy = new Map((props.winding ?? []).map((w) => [w.point_index, w]));

  return (
    <figure className="m-0" data-testid="complex-figure">
      <div
        ref={wrapRef}
        className="relative mx-auto select-none"
        style={{
          aspectRatio: `${VW} / ${VH}`,
          width: `min(100%, ${Math.round(620 * (VW / VH))}px)`,
        }}
      >
        <div
          className="absolute overflow-hidden rounded-sm bg-sunk"
          style={{
            left: `${(M.l / VW) * 100}%`,
            top: `${(M.t / VH) * 100}%`,
            width: `${(PLOT_W / VW) * 100}%`,
            height: `${(plotH / VH) * 100}%`,
          }}
        >
          {grid && <DomainColouring grid={grid} levelLines={props.levelLines} />}
        </div>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${VW} ${VH}`}
          role="img"
          aria-label={props.label ?? "Complex plane picture"}
          className={`absolute inset-0 h-full w-full text-ink ${drawing?.active || handles.length > 0 ? "touch-none" : ""}`}
          onPointerMove={onSvgMove}
          onPointerLeave={() => setHover(null)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={0} y={0} width={PLOT_W} height={plotH} />
            </clipPath>
          </defs>
          <g transform={`translate(${M.l} ${M.t})`}>
            {/* frame, grid, axes, ticks */}
            <rect x={0} y={0} width={PLOT_W} height={plotH} fill="none" stroke="var(--rule)" />
            <g
              stroke="var(--ink)"
              strokeOpacity={0.18}
              strokeWidth={0.6}
              clipPath={`url(#${clipId})`}
            >
              {ticksRe.map((v) => {
                const x = toPx(view, v, 0)[0];
                return <line key={`gr${v}`} x1={x} x2={x} y1={0} y2={plotH} />;
              })}
              {ticksIm.map((v) => {
                const y = toPx(view, 0, v)[1];
                return <line key={`gi${v}`} y1={y} y2={y} x1={0} x2={PLOT_W} />;
              })}
            </g>
            <g
              stroke="var(--ink)"
              strokeOpacity={0.55}
              strokeWidth={1}
              clipPath={`url(#${clipId})`}
            >
              {win.im[0] <= 0 && win.im[1] >= 0 && (
                <line x1={0} x2={PLOT_W} y1={origin[1]} y2={origin[1]} data-testid="axis-re" />
              )}
              {win.re[0] <= 0 && win.re[1] >= 0 && (
                <line y1={0} y2={plotH} x1={origin[0]} x2={origin[0]} data-testid="axis-im" />
              )}
            </g>
            <g fill="currentColor" fontSize={fs} className="text-muted">
              {ticksRe.map((v) => (
                <text
                  key={`tr${v}`}
                  x={toPx(view, v, 0)[0]}
                  y={plotH + 1.35 * fs}
                  textAnchor="middle"
                >
                  {formatNumber(v, 3)}
                </text>
              ))}
              {ticksIm.map((v) => (
                <text key={`ti${v}`} x={-6} y={toPx(view, 0, v)[1] + 0.35 * fs} textAnchor="end">
                  {formatNumber(v, 3)}
                </text>
              ))}
              <text
                x={PLOT_W / 2}
                y={plotH + 2.8 * fs}
                textAnchor="middle"
                fontStyle="italic"
                data-testid="title-re"
              >
                Re
              </text>
              <text
                transform={`translate(${-M.l + fs} ${plotH / 2}) rotate(-90)`}
                textAnchor="middle"
                fontStyle="italic"
                data-testid="title-im"
              >
                Im
              </text>
            </g>

            <g clipPath={`url(#${clipId})`}>
              {/* branch cuts */}
              {cuts.map((c, k) => {
                const a = toPx(view, c.from[0], c.from[1]);
                const b = toPx(view, c.to[0], c.to[1]);
                return (
                  <g key={`cut${k}`} data-testid="cut">
                    <line
                      x1={a[0]}
                      y1={a[1]}
                      x2={b[0]}
                      y2={b[1]}
                      stroke="var(--paper)"
                      strokeWidth={4.5}
                    />
                    <line
                      x1={a[0]}
                      y1={a[1]}
                      x2={b[0]}
                      y2={b[1]}
                      stroke="var(--warn)"
                      strokeWidth={2}
                      strokeDasharray="7 5"
                    />
                    <title>{`Branch cut${c.function_latex ? ` of ${c.function_latex}` : ""}`}</title>
                  </g>
                );
              })}

              {/* the browser's preview of the contour */}
              {!showPath && props.previewPath && props.previewPath.length > 1 && (
                <g data-testid="preview-path">
                  <path
                    d={polyline(props.previewPath, view)}
                    fill="none"
                    stroke="var(--paper)"
                    strokeWidth={5}
                  />
                  <path
                    d={polyline(props.previewPath, view)}
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth={2.2}
                    strokeDasharray="6 4"
                  />
                  {previewHeads.map((a, k) => (
                    <Arrow key={k} view={view} a={a} />
                  ))}
                </g>
              )}

              {/* the engine's contour */}
              {showPath && (
                <g data-testid="contour-path">
                  <path
                    d={polyline(props.path!, view)}
                    fill="none"
                    stroke="var(--paper)"
                    strokeWidth={5.4}
                    strokeLinejoin="round"
                  />
                  <path
                    d={polyline(props.path!, view)}
                    fill="none"
                    stroke="var(--ink)"
                    strokeWidth={2.4}
                    strokeLinejoin="round"
                  />
                  {pathHeads.map((a, k) => (
                    <Arrow key={k} view={view} a={a} />
                  ))}
                </g>
              )}

              {/* a path being drawn */}
              {drawing && (drawing.points.length > 0 || liveStroke.length > 0) && (
                <g data-testid="drawn-path">
                  {(() => {
                    const pts = drawing.closed
                      ? [...drawing.points, drawing.points[0]!]
                      : drawing.points;
                    const d = pts.length > 1 ? polyline(pts, view) : "";
                    return d ? (
                      <>
                        <path d={d} fill="none" stroke="var(--paper)" strokeWidth={5} />
                        <path d={d} fill="none" stroke="var(--accent)" strokeWidth={2.2} />
                      </>
                    ) : null;
                  })()}
                  {liveStroke.length > 1 && (
                    <path
                      d={polyline(liveStroke, view)}
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth={1.6}
                      strokeOpacity={0.7}
                    />
                  )}
                  {drawing.points.map((p, k) => {
                    const [x, y] = toPx(view, p[0], p[1]);
                    return (
                      <circle
                        key={k}
                        cx={x}
                        cy={y}
                        r={k === 0 ? 5.5 : 3.5}
                        fill={k === 0 ? "var(--accent-soft)" : "var(--accent)"}
                        stroke="var(--accent)"
                        strokeWidth={1.4}
                      />
                    );
                  })}
                </g>
              )}

              {/* singular points and zeros, with their winding numbers */}
              {points.map((p, k) => {
                const [x, y] = toPx(view, p.re, p.im);
                const w = windingBy.get(k);
                return (
                  <g
                    key={`pt${k}`}
                    data-testid="point-marker"
                    data-kind={p.kind}
                    data-selected={props.selectedPoint === k ? "true" : "false"}
                    {...(props.onPointSelect
                      ? {
                          role: "button",
                          tabIndex: 0,
                          "aria-pressed": props.selectedPoint === k,
                          "aria-label": `${MARK_NAMES[p.kind]} at ${formatComplex(p.re, p.im)}`,
                          className: "cursor-pointer outline-none",
                          onClick: () => props.onPointSelect?.(k),
                          onKeyDown: (e: React.KeyboardEvent) => {
                            if (e.key === "Enter" || e.key === " ") {
                              e.preventDefault();
                              props.onPointSelect?.(k);
                            }
                          },
                        }
                      : {})}
                  >
                    {props.selectedPoint === k && (
                      <circle
                        cx={x}
                        cy={y}
                        r={11}
                        fill="none"
                        stroke="var(--accent)"
                        strokeWidth={2.2}
                      />
                    )}
                    <Marker kind={p.kind} x={x} y={y} />
                    {p.order != null && p.order > 1 && (
                      <text
                        x={x + 7}
                        y={y + 15}
                        fontSize={10.5}
                        fill="var(--ink)"
                        stroke="var(--paper)"
                        strokeWidth={3}
                        paintOrder="stroke"
                      >
                        {p.order}
                      </text>
                    )}
                    <title>{`${MARK_NAMES[p.kind]} at ${formatComplex(p.re, p.im)}${p.order != null ? `, order ${p.order}` : ""}`}</title>
                    {w && (
                      <g data-testid="winding-badge" data-preview={w.preview ? "true" : "false"}>
                        <rect
                          x={x + 8}
                          y={y - 22}
                          width={w.preview ? 38 : 26}
                          height={15}
                          rx={7}
                          fill="var(--paper-raised)"
                          stroke={w.preview ? "var(--rule)" : "var(--accent)"}
                          strokeDasharray={w.preview ? "3 2" : undefined}
                        />
                        <text
                          x={x + 8 + (w.preview ? 19 : 13)}
                          y={y - 11}
                          fontSize={10.5}
                          textAnchor="middle"
                          fill="var(--ink)"
                        >
                          {w.n == null ? "—" : `${w.n}`}
                          {w.preview ? " ~" : ""}
                        </text>
                        <title>
                          {w.n == null
                            ? "No winding number: the path is open or passes through this point"
                            : `Winding number ${w.n}${w.preview ? " (preview from the drawn path, not yet checked by the engine)" : ""}`}
                        </title>
                      </g>
                    )}
                  </g>
                );
              })}
            </g>

            {/* picked points: where the value of f was asked for */}
            {(props.picked ?? []).map((p, k) => {
              const [x, y] = toPx(view, p[0], p[1]);
              const d = `M${x - 6} ${y}L${x + 6} ${y}M${x} ${y - 6}L${x} ${y + 6}`;
              return (
                <g key={`pick${k}`} data-testid="picked-marker">
                  <path d={d} fill="none" stroke="var(--paper)" strokeWidth={4.6} />
                  <path d={d} fill="none" stroke="var(--accent)" strokeWidth={2} />
                  <title>{`value of f asked at ${formatComplex(p[0], p[1])}`}</title>
                </g>
              );
            })}

            {/* pick surface: a click reads f there (not while drawing; under the handles) */}
            {props.onPick && !drawing?.active && (
              <rect
                data-testid="pick-surface"
                x={0}
                y={0}
                width={PLOT_W}
                height={plotH}
                fill="transparent"
                style={{ cursor: "crosshair" }}
                onClick={pick}
              />
            )}

            {/* draw surface: under the handles, above everything else */}
            {drawing?.active && (
              <rect
                data-testid="draw-surface"
                x={0}
                y={0}
                width={PLOT_W}
                height={plotH}
                fill="transparent"
                style={{ cursor: "crosshair" }}
                onPointerDown={startStroke}
                onPointerMove={moveStroke}
                onPointerUp={endStroke}
                onPointerCancel={endStroke}
              />
            )}

            {/* draggable handles */}
            {handles.map((h) => {
              const [x, y] = toPx(view, h.re, h.im);
              return (
                <g
                  key={h.id}
                  role="slider"
                  tabIndex={0}
                  aria-label={h.label}
                  aria-valuetext={formatComplex(h.re, h.im)}
                  aria-valuenow={h.re}
                  data-testid={`handle-${h.id}`}
                  className="cursor-grab outline-none"
                  onFocus={() => setFocusId(h.id)}
                  onBlur={() => setFocusId((f) => (f === h.id ? null : f))}
                  onPointerDown={(e) => startDrag(e, h.id)}
                  onPointerMove={moveDrag}
                  onPointerUp={endDrag}
                  onPointerCancel={endDrag}
                  onKeyDown={(e) => keyMove(e, h)}
                >
                  <circle cx={x} cy={y} r={14} fill="transparent" />
                  <circle
                    cx={x}
                    cy={y}
                    r={7}
                    fill="var(--accent)"
                    stroke="var(--paper)"
                    strokeWidth={2}
                  />
                  <circle
                    cx={x}
                    cy={y}
                    r={9.5}
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth={1}
                  />
                  {focusId === h.id && (
                    <circle
                      cx={x}
                      cy={y}
                      r={13}
                      fill="none"
                      stroke="var(--ink)"
                      strokeWidth={2}
                      strokeDasharray="3 2"
                      data-testid="handle-focus"
                    />
                  )}
                  <title>{h.label}</title>
                </g>
              );
            })}
          </g>
        </svg>
      </div>
      <figcaption className="mt-2 space-y-1 text-xs text-muted">
        <p data-testid="hover-readout" aria-live="off">
          {hover === null
            ? grid
              ? "Move over the picture to read z, the phase and the size of f(z)."
              : ""
            : hover.undef
              ? `z = ${formatComplex(hover.re, hover.im, 3)}: undefined here (a pole, an overflow or a non-finite value).`
              : hover.phase == null
                ? `z = ${formatComplex(hover.re, hover.im, 3)}`
                : `z = ${formatComplex(hover.re, hover.im, 3)}; arg f(z) ≈ ${(hover.phase / Math.PI).toFixed(2)}π; |f(z)| ${hover.abs === null ? "is huge or infinite" : `≈ ${formatNumber(hover.abs, 2)}`}`}
        </p>
        <p className="flex flex-wrap gap-x-4 gap-y-1" data-testid="figure-legend">
          <span>× pole</span>
          <span>○ zero</span>
          <span>✱ essential singularity</span>
          <span>◆ branch point</span>
          <span>dashed: branch cut</span>
          <span>
            hue: arg f; lightness: |f| (black at zeros, mid-tone at |f| = 1, white at poles)
          </span>
        </p>
        <p data-testid="not-evidence">
          The picture shows samples on a grid; it is not a proof. Phase and magnitude are quantised
          to 256 levels.
        </p>
      </figcaption>
    </figure>
  );
}
