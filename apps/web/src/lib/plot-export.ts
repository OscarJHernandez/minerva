import type { PlotCurve, PlotResult } from "./plot-types";

/** The points of a curve as (x, y) rows: a function or density along its runs, a mass function by value. */
export function curvePoints(curve: PlotCurve): [number, number][] {
  return curve.kind === "mass" ? curve.mass : curve.segments.flat();
}

function field(text: string): string {
  // A cell starting with = + - @ (or a tab/carriage return) is a formula to a spreadsheet: prefix a quote so it
  // is read as text (a label is the model's or the user's text, e.g. "- \\frac{1}{x}").
  const safe = /^[=+\-@\t\r]/.test(text) ? `'${text}` : text;
  return /[",\n\r]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
}

/** The contours as CSV: one row per polyline vertex (probability, c, vertex index, x, y); the grid is not exported. */
export function contourCsv(result: PlotResult): string {
  const rows = ["probability,c,vertex,x,y"];
  for (const contour of result.contours ?? []) {
    contour.polyline.forEach(([x, y], k) => {
      rows.push(
        [field(contour.probability_text), String(contour.c), String(k), String(x), String(y)].join(
          ",",
        ),
      );
    });
  }
  return rows.join("\n") + "\n";
}

/** The whole result as CSV: one row per sampled point (curve, x, y), a gap is not a row. */
export function plotCsv(result: PlotResult): string {
  if ((result.contours ?? []).length > 0) return contourCsv(result);
  const rows = ["curve,kind,x,y"];
  for (const curve of result.curves) {
    for (const [x, y] of curvePoints(curve)) {
      rows.push([field(curve.label), curve.kind, String(x), String(y)].join(","));
    }
  }
  return rows.join("\n") + "\n";
}

/** A number in a table: short, exact enough to read off, never "NaN". */
export function formatValue(v: number): string {
  if (!Number.isFinite(v)) return "";
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a >= 1e5 || a < 1e-4 ? v.toExponential(4) : String(Number(v.toPrecision(6)));
}

/** A small probability with two significant digits: 1e-6, 1.4e-6, 0.012 (never 1.0000e-6). */
export function formatProbability(p: number): string {
  if (!Number.isFinite(p)) return "";
  if (p === 0) return "0";
  return p < 1e-3 ? Number(p.toPrecision(2)).toExponential() : String(Number(p.toPrecision(2)));
}

const VAR_USE = /var\((--[a-z0-9-]+)\)/g;

/**
 * The chart's `<svg>` as a stand-alone file: the theme's custom properties and `currentColor` are replaced by
 * the colours they have on the page, because a downloaded file has no theme to resolve them.
 */
export function serializeSvg(svg: SVGSVGElement): string {
  const style = getComputedStyle(svg);
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const resolve = (value: string): string =>
    value
      .replace(VAR_USE, (_, name: string) => style.getPropertyValue(name).trim() || "currentColor")
      .replace(/currentColor/g, style.color || "#000");
  for (const el of [clone, ...Array.from(clone.querySelectorAll("*"))]) {
    for (const attr of ["stroke", "fill"]) {
      const value = el.getAttribute(attr);
      if (value && (value.includes("var(") || value.includes("currentColor"))) {
        el.setAttribute(attr, resolve(value));
      }
    }
  }
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.removeAttribute("style");
  const [, , w, h] = (clone.getAttribute("viewBox") ?? "0 0 520 300").split(/\s+/);
  clone.setAttribute("width", w ?? "520");
  clone.setAttribute("height", h ?? "300");
  const background = style.getPropertyValue("--paper-raised").trim() || "#ffffff";
  const rect = clone.ownerDocument.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("width", "100%");
  rect.setAttribute("height", "100%");
  rect.setAttribute("fill", background);
  clone.insertBefore(rect, clone.firstChild);
  return new XMLSerializer().serializeToString(clone);
}

/** Offers `content` as a download in the browser (a Blob and a temporary link: no dependency). */
export function downloadText(filename: string, content: string, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/**
 * The chart as a PNG: its stand-alone SVG drawn on a canvas at `scale` times its size. Resolves to null where the
 * browser cannot decode or encode it (never a blank file).
 */
export function svgToPngBlob(svg: SVGSVGElement, scale = 2): Promise<Blob | null> {
  const text = serializeSvg(svg);
  const [, , w, h] = (svg.getAttribute("viewBox") ?? "0 0 520 300").split(/\s+/).map(Number);
  const width = Math.round((w ?? 520) * scale);
  const height = Math.round((h ?? 300) * scale);
  return new Promise((resolve) => {
    const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml;charset=utf-8" }));
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        URL.revokeObjectURL(url);
        resolve(null);
        return;
      }
      ctx.drawImage(image, 0, 0, width, height);
      URL.revokeObjectURL(url);
      canvas.toBlob((blob) => resolve(blob), "image/png");
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(null);
    };
    image.src = url;
  });
}

/** Offers the chart as `filename` (PNG); false when the browser could not produce the image. */
export async function downloadPng(filename: string, svg: SVGSVGElement): Promise<boolean> {
  const blob = await svgToPngBlob(svg);
  if (!blob) return false;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  return true;
}
