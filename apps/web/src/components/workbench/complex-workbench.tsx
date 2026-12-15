"use client";

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ApiError, api } from "@/lib/api";
import { handlesOf, simplifyRdp, moveHandle } from "@/lib/complex-plane";
import {
  CONTOUR_FORMS,
  parseText,
  plan,
  roundSpec,
  sentencesOf,
  withContour,
  withPolygonClosed,
  withPolygonPoint,
  withPolygonPoints,
  withMarkedPoint,
  withValuePoint,
  pointText,
  type PlannedRequest,
} from "@/lib/complex-plane-text";
import type { ComplexPlaneResult, PlaneWindow } from "@/lib/complex-plane-types";
import { ComplexExplorer, type ResidueAnswer, type ValueAnswer } from "../complex/complex-explorer";
import { ComplexRefusal, ComplexResults, ValueLine } from "../complex/complex-results";

/** Pause after typing before the text is read, and before the engine is asked. */
export const READ_DELAY_MS = 450;
export const ASK_DELAY_MS = 700;

type Entry =
  | { state: "loading" }
  | { state: "done"; result: ComplexPlaneResult }
  | { state: "error"; message: string };

const CONTOUR_LIST = CONTOUR_FORMS.map((c) => c.form).join("   ·   ");

/**
 * Complex-plane mode: one text box, the picture and sentences. The text is the single source of truth;
 * dragging a handle or clicking corners on the picture rewrites it. No model is involved. The window and
 * every contour number are the user's; a missing one is named, never filled in. The picture is samples,
 * never a proof.
 */
export function ComplexWorkbench({ onUnauthorized }: { onUnauthorized?: () => void }) {
  const [text, setText] = useState("");
  const [shown, setShown] = useState("");
  const [sent, setSent] = useState("");
  const [entries, setEntries] = useState<Record<string, Entry>>({});
  const fired = useRef(new Set<string>());
  const [retry, setRetry] = useState(0);
  const [lastPicture, setLastPicture] = useState<{
    key: string;
    result: ComplexPlaneResult;
    window: PlaneWindow;
  } | null>(null);

  // typing is read after a pause; the engine is asked after another
  useEffect(() => {
    const t = setTimeout(() => setShown(text), READ_DELAY_MS);
    return () => clearTimeout(t);
  }, [text]);
  useEffect(() => {
    const t = setTimeout(() => setSent(shown), ASK_DELAY_MS);
    return () => clearTimeout(t);
  }, [shown]);

  const model = useMemo(() => parseText(shown), [shown]);
  const wanted = useMemo(() => plan(model), [model]);
  const toSend = useMemo(() => plan(parseText(sent)), [sent]);

  const pictureKey = wanted.picture ? `picture:${wanted.picture.key}` : null;

  const ask = useCallback(
    (req: PlannedRequest, id: string) => {
      if (fired.current.has(id)) return;
      fired.current.add(id);
      setEntries((e) => ({ ...e, [id]: { state: "loading" } }));
      api
        .complexPlane(req.args)
        .then((result) => {
          setEntries((e) => ({ ...e, [id]: { state: "done", result } }));
          if (req.args.action === "picture" && result.status === "ok" && req.args.window) {
            setLastPicture({ key: id, result, window: req.args.window });
          }
        })
        .catch((err: unknown) => {
          if (err instanceof ApiError && err.status === 401) onUnauthorized?.();
          setEntries((e) => ({
            ...e,
            [id]: {
              state: "error",
              message: err instanceof ApiError ? err.message : "The request could not be run.",
            },
          }));
        });
    },
    [onUnauthorized],
  );

  useEffect(() => {
    if (toSend.picture) ask(toSend.picture, `picture:${toSend.picture.key}`);
    for (const a of toSend.analyses) ask(a, a.key);
  }, [toSend, ask, retry]);

  /** read and ask now: Ctrl or Cmd + Enter */
  function runNow() {
    setShown(text);
    setSent(text);
    // a failed request is asked again
    setRetry((n) => n + 1);
    setEntries((e) => {
      const next = { ...e };
      for (const [k, v] of Object.entries(next)) {
        if (v.state === "error") {
          delete next[k];
          fired.current.delete(k);
        }
      }
      return next;
    });
  }

  /** a change made on the picture: the text is rewritten and read at once */
  function rewrite(next: string) {
    setText(next);
    setShown(next);
  }

  const spec = model.contour?.spec ?? null;
  const picEntry = pictureKey ? entries[pictureKey] : undefined;
  const picture =
    picEntry?.state === "done" && picEntry.result.status === "ok"
      ? { key: pictureKey!, result: picEntry.result, window: wanted.picture!.args.window! }
      : lastPicture;
  const pictureRefusal =
    picEntry?.state === "done" && picEntry.result.status !== "ok" ? picEntry.result : null;
  const stale = picture !== null && picture.key !== pictureKey;
  const win = picture?.window ?? null;

  const drawing =
    win && spec?.kind === "polygon" && !spec.closed
      ? {
          active: true,
          points: spec.points,
          closed: false,
          onClick: (re: number, im: number) => {
            rewrite(withPolygonPoint(text, [round(re), round(im)]));
          },
          onStroke: (pts: [number, number][]) => {
            const px = (win.re[1] - win.re[0]) / 600;
            let add = simplifyRdp(pts, px * 2);
            let close = false;
            const first = spec.points[0] ?? add[0];
            const end = add[add.length - 1];
            if (first && end && add.length >= 2 && spec.points.length + add.length >= 4) {
              if (Math.hypot(end[0] - first[0], end[1] - first[1]) <= px * 12) {
                close = true;
                add = add.slice(0, -1);
              }
            }
            let next = withPolygonPoints(
              text,
              add.map((p) => [round(p[0]), round(p[1])] as [number, number]),
            );
            if (close) next = withPolygonClosed(next);
            rewrite(next);
          },
          onClose: () => rewrite(withPolygonClosed(text)),
        }
      : undefined;

  const handles = spec && (model.contour?.ready || spec.kind === "polygon") ? handlesOf(spec) : [];

  function onHandleMove(id: string, re: number, im: number) {
    // read the text as it is now: a drag can start while the last typing is not yet read
    const current = parseText(text).contour?.spec;
    if (!current) return;
    rewrite(withContour(text, roundSpec(moveHandle(current, id, round(re), round(im)))));
  }

  // answers for exactly the statements on screen
  const answerOf = (r: PlannedRequest): ComplexPlaneResult | null => {
    const e = entries[r.key];
    return e?.state === "done" ? e.result : null;
  };
  const integ = wanted.analyses.find((a) => a.kind === "integrate");
  const wind = wanted.analyses.find((a) => a.kind === "contour");
  const answer = (integ && answerOf(integ)) ?? (wind && answerOf(wind)) ?? null;
  const residues: ResidueAnswer[] = wanted.analyses
    .filter((a) => a.kind === "residue")
    .flatMap((a) => {
      const result = answerOf(a);
      return result && a.residue
        ? [{ label: `at ${pointText(a.residue.point, a.residue.exact)}`, result }]
        : [];
    });
  const values: ValueAnswer[] = wanted.analyses
    .filter((a) => a.kind === "value" && a.value)
    .map((a) => ({
      at: a.value!.point,
      label: pointText(a.value!.point, a.value!.exact),
      result: answerOf(a),
    }));
  const waiting = [pictureKey, ...wanted.analyses.map((a) => a.key)].some(
    (k) => k && entries[k]?.state === "loading",
  );
  const errors = [pictureKey, ...wanted.analyses.map((a) => a.key)].flatMap((k) => {
    const e = k ? entries[k] : undefined;
    return e?.state === "error" ? [e.message] : [];
  });
  const sentences = sentencesOf(model);

  // While the engine answers a changed contour the old answer is gone and the new one not yet there: the result
  // area keeps the height it had, so the page does not get shorter, the browser does not scroll up under the
  // pointer, and a handle being dragged stays under the hand.
  const pending = [pictureKey, ...wanted.analyses.map((a) => a.key)].some(
    (k) => k && (!entries[k] || entries[k]?.state === "loading"),
  );
  const resultRef = useRef<HTMLDivElement>(null);
  const [held, setHeld] = useState(0);
  useLayoutEffect(() => {
    if (!pending && resultRef.current) setHeld(resultRef.current.offsetHeight);
  }, [pending, entries, shown]);

  // Below the picture once there is one: a line that appears or goes while you drag a handle or click corners
  // would move the picture under the pointer.
  const feedback = (
    <>
      {sentences.length > 0 && (
        <ul className="space-y-1 text-sm text-warn" data-testid="complex-problems">
          {sentences.map((s, k) => (
            <li key={k}>{s}</li>
          ))}
        </ul>
      )}
      {errors.map((m, k) => (
        <p key={k} role="alert" className="text-sm text-bad">
          {m}
        </p>
      ))}
      {waiting && (
        <p role="status" className="text-sm text-muted">
          Asking the engine…
        </p>
      )}
    </>
  );

  return (
    <section aria-labelledby="complex-workbench-heading" className="space-y-4">
      <h2 id="complex-workbench-heading" className="font-serif text-xl">
        Complex plane
      </h2>
      <div className="space-y-4">
        <div className="space-y-2">
          <textarea
            aria-label="Complex plane statements"
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                runNow();
              }
            }}
            rows={6}
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
            placeholder={
              "f = 1/(z^2+1)\nwindow -3..3, -3..3\ncontour |z - i| = 1\nintegrate\nresidue at i terms 3"
            }
            className="block w-full resize-y rounded border border-rule bg-raised px-3 py-2 font-mono text-sm leading-relaxed text-ink placeholder:text-muted/70"
            data-testid="complex-text"
          />
          <p className="text-xs text-muted" data-testid="complex-hint">
            One statement per line, or separated by <span className="font-mono">;</span>. It is read
            after a pause; Ctrl or Cmd + Enter reads it now. Drag a handle on the picture to change
            the contour line, or type <span className="font-mono">polygon</span> and click the
            picture to add corners. The window and every number are yours: nothing is filled in.
            Other lines: <span className="font-mono">a = 2</span>,{" "}
            <span className="font-mono">cut pow 2*pi</span>,{" "}
            <span className="font-mono">integrate</span>, <span className="font-mono">winding</span>
            , <span className="font-mono">residue at z0 terms 3</span>,{" "}
            <span className="font-mono">value at z0</span> (or click the picture),{" "}
            <span className="font-mono">levels</span>.
          </p>
          <p className="text-xs text-muted" data-testid="complex-contours">
            Contours: <span className="font-mono">{CONTOUR_LIST}</span>
          </p>
          {!win && feedback}
        </div>

        <div
          className="min-w-0"
          ref={resultRef}
          style={pending && held > 0 ? { minHeight: held } : undefined}
          data-testid="complex-result-area"
        >
          {pictureRefusal && (
            <div className="mb-3" data-testid="complex-result">
              <ComplexRefusal result={pictureRefusal} />
              <p className="mt-1 text-xs text-warn">No picture is shown.</p>
            </div>
          )}
          {!win && !pictureRefusal && (
            <p
              className="rounded-lg border border-dashed border-rule p-4 text-sm text-muted"
              data-testid="empty-state"
            >
              The picture appears once there is a function and a window: you choose the region of
              the plane to look at, and Minerva does not pick one for you.
            </p>
          )}
          {!win && (answer || residues.length > 0 || values.length > 0) && (
            <div className="mt-3 space-y-3" data-testid="complex-answers">
              {answer && <ComplexResults result={answer} points={[]} />}
              {residues.map((r, k) => (
                <div key={k}>
                  <h4 className="mb-1 text-sm font-medium">Residue {r.label}</h4>
                  <ComplexResults result={r.result} points={[]} />
                </div>
              ))}
              {values.map((v, k) => (
                <ValueLine key={k} at={v.at} result={v.result} />
              ))}
            </div>
          )}
          {win && picture && (
            <div data-testid="complex-result">
              <ComplexExplorer
                window={win}
                picture={picture.result}
                contour={model.contour?.ready || spec?.kind === "polygon" ? spec : null}
                answer={answer}
                residues={residues}
                values={values}
                onPick={(re, im, marked) =>
                  rewrite(
                    marked
                      ? withMarkedPoint(text, [re, im], marked.kind)
                      : withValuePoint(text, [round(re), round(im)]),
                  )
                }
                pictureStale={stale}
                levelLines={model.levels}
                handles={handles}
                onHandleMove={onHandleMove}
                drawing={drawing}
              />
            </div>
          )}
          {win && <div className="mt-3 space-y-2">{feedback}</div>}
        </div>
      </div>
    </section>
  );
}

/** What a click writes: three decimals of the plane, not the browser's float. */
function round(v: number): number {
  return Math.round(v * 1000) / 1000;
}
