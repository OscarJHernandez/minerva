"use client";

import { useState } from "react";
import type { ContourKind, ContourSpec, PlaneWindow, Pt } from "@/lib/complex-plane-types";
import {
  CONTOUR_KINDS,
  fieldsOf,
  handlesOf,
  hasOrientation,
  moveHandle,
  previewArrows,
  reversed,
  samplePreset,
  setField,
  simplifyRdp,
  specIsSendable,
  startingSpec,
  type Handle,
} from "@/lib/complex-plane";
import type { DrawingProps } from "./complex-plane-figure";

const FIELD =
  "min-w-0 rounded border border-rule bg-raised px-2 py-1.5 font-mono text-sm text-ink disabled:opacity-50";
const BTN =
  "rounded border border-rule bg-raised px-3 py-1.5 text-sm text-ink hover:bg-sunk disabled:opacity-50";

export interface ContourController {
  spec: ContourSpec | null;
  /** false while the numbers are the editor's starting position and not yet the user's */
  confirmed: boolean;
  drawMode: boolean;
  /** a contour the engine can be asked about: valid numbers the user has taken as their own */
  ready: boolean;
  chooseKind: (kind: ContourKind | "none") => void;
  confirm: () => void;
  startDraw: () => void;
  stopDraw: () => void;
  undo: () => void;
  clear: () => void;
  closePath: () => void;
  reverse: () => void;
  patch: (change: Partial<ContourSpec>) => void;
  setNumber: (key: string, value: number) => void;
  handles: Handle[];
  /** props for the figure */
  figure: {
    handles: Handle[];
    onHandleMove: (id: string, re: number, im: number) => void;
    drawing: DrawingProps | undefined;
    previewPath: Pt[] | undefined;
    previewArrows: { at: Pt; dir: Pt }[] | undefined;
    closed: boolean;
  };
}

/**
 * The state of the contour editor, shared by the figure (which carries the handles and the drawing
 * surface) and the panel of controls. Every number it holds starts as the user's only after they move a
 * handle, type a value, draw, or press "Use this position".
 */
export function useContourEditor(
  window: PlaneWindow | null,
  initial: ContourSpec | null = null,
): ContourController {
  const [spec, setSpec] = useState<ContourSpec | null>(initial);
  const [confirmed, setConfirmed] = useState(initial !== null);
  const [drawMode, setDrawMode] = useState(false);
  const [log, setLog] = useState<number[]>([]);

  const spanRe = window ? window.re[1] - window.re[0] : 1;
  const px = spanRe / 600; // plane units per plot pixel

  function touch(next: ContourSpec | null) {
    setSpec(next);
    setConfirmed(next !== null);
  }

  function chooseKind(kind: ContourKind | "none") {
    setDrawMode(false);
    setLog([]);
    if (kind === "none" || !window) {
      setSpec(null);
      setConfirmed(false);
      return;
    }
    setSpec(startingSpec(kind, window));
    setConfirmed(false);
  }

  function startDraw() {
    setDrawMode(true);
    setLog([]);
    touch({ kind: "polygon", points: [], closed: false });
  }

  function poly(): Extract<ContourSpec, { kind: "polygon" }> {
    return spec?.kind === "polygon" ? spec : { kind: "polygon", points: [], closed: false };
  }

  const drawing: DrawingProps | undefined =
    drawMode && spec?.kind === "polygon"
      ? {
          active: !spec.closed,
          points: spec.points,
          closed: spec.closed,
          onClick: (re, im) => {
            const p = poly();
            setLog((l) => [...l, p.points.length]);
            touch({ ...p, points: [...p.points, [re, im]] });
          },
          onStroke: (pts) => {
            const p = poly();
            let add = simplifyRdp(pts, px * 2);
            let close = false;
            const first = p.points[0] ?? add[0];
            const end = add[add.length - 1];
            if (first && end && add.length >= 2 && p.points.length + add.length >= 4) {
              if (Math.hypot(end[0] - first[0], end[1] - first[1]) <= px * 12) {
                close = true;
                add = add.slice(0, -1);
              }
            }
            setLog((l) => [...l, p.points.length]);
            touch({ ...p, points: [...p.points, ...add], closed: close });
          },
          onClose: () => {
            const p = poly();
            if (p.points.length >= 3) touch({ ...p, closed: true });
          },
        }
      : undefined;

  function undo() {
    if (spec?.kind !== "polygon") return;
    if (spec.closed) return touch({ ...spec, closed: false });
    const keep = log.length > 0 ? log[log.length - 1]! : Math.max(0, spec.points.length - 1);
    setLog((l) => l.slice(0, -1));
    touch({ ...spec, points: spec.points.slice(0, keep) });
  }

  const sampled = spec ? samplePreset(spec) : null;
  const handles = spec && !drawMode ? handlesOf(spec) : [];
  const ready = spec !== null && confirmed && specIsSendable(spec);

  return {
    spec,
    confirmed,
    drawMode,
    ready,
    chooseKind,
    confirm: () => setConfirmed(spec !== null),
    startDraw,
    stopDraw: () => setDrawMode(false),
    undo,
    clear: () => {
      setLog([]);
      if (spec?.kind === "polygon") touch({ kind: "polygon", points: [], closed: false });
    },
    closePath: () => {
      if (spec?.kind === "polygon" && spec.points.length >= 3) touch({ ...spec, closed: true });
    },
    reverse: () => spec && touch(reversed(spec)),
    patch: (change) => spec && touch({ ...spec, ...change } as ContourSpec),
    setNumber: (key, value) => spec && touch(setField(spec, key, value)),
    handles,
    figure: {
      handles,
      onHandleMove: (id, re, im) => spec && touch(moveHandle(spec, id, re, im)),
      drawing,
      previewPath: sampled?.path,
      previewArrows: sampled ? previewArrows(sampled.path) : undefined,
      closed: sampled?.closed ?? false,
    },
  };
}

function fmt(v: number): string {
  return Number.isFinite(v) ? String(Number(v.toPrecision(6))) : "";
}

/** A number the user can type; the text is kept while they type and follows the handle when it moves. */
function NumberField({
  label,
  value,
  onCommit,
  optional = false,
}: {
  label: string;
  value: number;
  onCommit: (v: number) => void;
  optional?: boolean;
}) {
  const [text, setText] = useState(fmt(value));
  const [seen, setSeen] = useState(value);
  // follow the value when a handle moves it, but never rewrite what the user is typing
  if (value !== seen) {
    setSeen(value);
    if (Number(text) !== value && !(text.trim() === "" && !Number.isFinite(value)))
      setText(fmt(value));
  }
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
      {label}
      <input
        value={text}
        inputMode="decimal"
        placeholder={optional ? "none" : undefined}
        onChange={(e) => {
          setText(e.target.value);
          const v = Number(e.target.value);
          if (e.target.value.trim() !== "" && Number.isFinite(v)) onCommit(v);
        }}
        className={`${FIELD} w-28`}
      />
    </label>
  );
}

function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: [T, string][];
  onChange: (v: T) => void;
}) {
  return (
    <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value as T)} className={FIELD}>
        {options.map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
    </label>
  );
}

/** The controls of the contour editor: preset, drawing, typed numbers mirroring the handles. */
export function ContourEditor({
  controller: c,
  disabled = false,
}: {
  controller: ContourController;
  disabled?: boolean;
}) {
  const spec = c.spec;
  const fields = spec ? fieldsOf(spec) : [];
  const poly = spec?.kind === "polygon" ? spec : null;
  return (
    <section aria-label="Contour" className="space-y-3" data-testid="contour-editor">
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex min-w-0 flex-col gap-1 text-xs text-muted">
          Contour
          <select
            value={c.drawMode || spec?.kind === "polygon" ? "none" : (spec?.kind ?? "none")}
            onChange={(e) => c.chooseKind(e.target.value as ContourKind | "none")}
            disabled={disabled}
            className={FIELD}
            aria-label="Contour preset"
          >
            <option value="none">No contour</option>
            {CONTOUR_KINDS.map((k) => (
              <option key={k.kind} value={k.kind}>
                {k.label}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className={BTN}
          aria-pressed={c.drawMode}
          disabled={disabled}
          onClick={() => (c.drawMode ? c.stopDraw() : c.startDraw())}
        >
          {c.drawMode ? "Stop drawing" : "Draw by hand"}
        </button>
        {spec && hasOrientation(spec.kind) && (
          <Segmented
            label="Direction"
            value={(spec as { orientation?: "ccw" | "cw" }).orientation ?? "ccw"}
            options={[
              ["ccw", "Counter-clockwise"],
              ["cw", "Clockwise"],
            ]}
            onChange={(o) => c.patch({ orientation: o } as Partial<ContourSpec>)}
          />
        )}
        {spec && (
          <button type="button" className={BTN} onClick={c.reverse} disabled={disabled}>
            Reverse orientation
          </button>
        )}
      </div>

      {c.drawMode && poly && (
        <div className="space-y-2" data-testid="draw-controls">
          <p className="text-sm text-muted">
            {poly.closed
              ? "The path is closed. Undo reopens it."
              : "Click to add a corner, or press and drag to sketch. Click the first point (or press Close path) to close it."}{" "}
            <span data-testid="vertex-count">{poly.points.length} points.</span>
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              className={BTN}
              onClick={c.undo}
              disabled={disabled || poly.points.length === 0}
            >
              Undo last point
            </button>
            <button
              type="button"
              className={BTN}
              onClick={c.clear}
              disabled={disabled || poly.points.length === 0}
            >
              Clear
            </button>
            <button
              type="button"
              className={BTN}
              onClick={c.closePath}
              disabled={disabled || poly.closed || poly.points.length < 3}
            >
              Close path
            </button>
          </div>
        </div>
      )}

      {spec && !c.drawMode && (
        <div className="space-y-3">
          {!c.confirmed && (
            <div
              role="note"
              data-testid="starting-position"
              className="rounded-md border border-warn/50 bg-warn-soft/40 px-3 py-2 text-xs"
            >
              <p className="font-medium text-warn">A starting position, not your numbers</p>
              <p className="mt-1 text-muted">
                The editor placed this contour so there is something to drag. Move a handle, type a
                value, or accept it as it is before it is used.
              </p>
              <button type="button" className={`${BTN} mt-2`} onClick={c.confirm}>
                Use this position
              </button>
            </div>
          )}
          {spec.kind === "polygon" ? null : (
            <>
              <div className="flex flex-wrap items-end gap-3">
                {(spec.kind === "semicircle" || spec.kind === "indented_semicircle") && (
                  <Segmented
                    label="Half plane"
                    value={spec.half}
                    options={[
                      ["upper", "Upper"],
                      ["lower", "Lower"],
                    ]}
                    onChange={(half) => c.patch({ half } as Partial<ContourSpec>)}
                  />
                )}
                {spec.kind === "indented_semicircle" && (
                  <Segmented
                    label="Pass the indents"
                    value={spec.side}
                    options={[
                      ["over", "Over (above the axis)"],
                      ["under", "Under (below the axis)"],
                    ]}
                    onChange={(side) => c.patch({ side } as Partial<ContourSpec>)}
                  />
                )}
                {spec.kind === "bromwich" && (
                  <Segmented
                    label="Close with an arc"
                    value={spec.close}
                    options={[
                      ["none", "No arc"],
                      ["left", "On the left"],
                      ["right", "On the right"],
                    ]}
                    onChange={(close) => c.patch({ close } as Partial<ContourSpec>)}
                  />
                )}
              </div>
              {spec.kind === "parametric" && (
                <div className="flex flex-wrap items-end gap-3">
                  <label className="flex min-w-0 flex-1 flex-col gap-1 text-xs text-muted">
                    z(t), an expression in t
                    <input
                      value={spec.z_of_t}
                      onChange={(e) => c.patch({ z_of_t: e.target.value } as Partial<ContourSpec>)}
                      className={FIELD}
                      spellCheck={false}
                      placeholder="exp(I*t)"
                    />
                  </label>
                  <label className="flex items-center gap-2 text-xs text-muted">
                    <input
                      type="checkbox"
                      checked={spec.closed ?? false}
                      onChange={(e) =>
                        c.patch({ closed: e.target.checked } as Partial<ContourSpec>)
                      }
                    />
                    Closed
                  </label>
                </div>
              )}
              <div className="flex flex-wrap items-end gap-3">
                {fields.map((f) => (
                  <NumberField
                    key={f.key}
                    label={f.label}
                    value={f.value}
                    optional={f.key === "radius" && spec.kind === "bromwich"}
                    onCommit={(v) => c.setNumber(f.key, v)}
                  />
                ))}
              </div>
              {spec.kind === "indented_semicircle" && (
                <div className="flex gap-2">
                  <button
                    type="button"
                    className={BTN}
                    onClick={() =>
                      c.patch({
                        indents: [
                          ...spec.indents,
                          { at: 0, eps: Math.max(spec.radius / 20, 1e-3) },
                        ],
                      } as Partial<ContourSpec>)
                    }
                  >
                    Add an indent
                  </button>
                  <button
                    type="button"
                    className={BTN}
                    disabled={spec.indents.length === 0}
                    onClick={() =>
                      c.patch({ indents: spec.indents.slice(0, -1) } as Partial<ContourSpec>)
                    }
                  >
                    Remove the last indent
                  </button>
                </div>
              )}
              {c.handles.length > 0 && (
                <p className="text-xs text-muted">
                  Drag a handle in the picture, or focus one and use the arrow keys (Shift for big
                  steps, Alt for fine ones). The fields above follow it.
                </p>
              )}
            </>
          )}
          {spec.kind === "polygon" && (
            <p className="text-xs text-muted">
              Drag a corner to move it, or focus it and use the arrow keys. {spec.points.length}{" "}
              points.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
