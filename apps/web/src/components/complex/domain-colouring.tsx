"use client";

import { useEffect, useRef } from "react";
import type { ComplexGrid } from "@/lib/complex-plane-types";
import { decodeB64, magnitudeFromByte } from "@/lib/complex-plane";

/**
 * Lightness from the magnitude byte, on a log scale of |f| so it uses the whole range: near black at a zero,
 * 0.5 where |f| = 1, near white at a pole (|f| of about 50 is already 0.88).
 */
export function lightness(byte: number): number {
  if (byte >= 255) return 0.97;
  const m = magnitudeFromByte(byte) ?? 1e6;
  if (m <= 0) return 0.03;
  return 0.5 + 0.47 * ((2 / Math.PI) * Math.atan(0.8 * Math.log(m)));
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
  };
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}

/** Number of bands of |f| the optional level lines divide the magnitude scale into. */
export const LEVEL_BANDS = 10;

/**
 * RGBA pixels of a domain colouring: hue from the phase of f, lightness from the magnitude scale, undefined
 * cells (poles, overflow, non-finite) fully transparent. With `levelLines` thin dark bands mark equal
 * steps of the magnitude scale. This is a picture of samples; it proves nothing.
 */
export function domainColourPixels(grid: ComplexGrid, levelLines = false): Uint8ClampedArray {
  const phase = decodeB64(grid.phase_b64);
  const mag = decodeB64(grid.magnitude_b64);
  const undef = decodeB64(grid.undefined_b64);
  const n = grid.width * grid.height;
  const out = new Uint8ClampedArray(n * 4);
  for (let k = 0; k < n; k++) {
    if (undef[k] || phase[k] === undefined || mag[k] === undefined) continue; // transparent
    let l = lightness(mag[k]!);
    if (levelLines) {
      const band = ((mag[k]! / 255) * LEVEL_BANDS) % 1;
      if (band < 0.09) l *= 0.7;
    }
    const [r, g, b] = hslToRgb((phase[k]! / 255) * 360, 0.75, l);
    out[4 * k] = r;
    out[4 * k + 1] = g;
    out[4 * k + 2] = b;
    out[4 * k + 3] = 255;
  }
  return out;
}

/** The grid drawn to a canvas, one cell per pixel, scaled by CSS to the figure. */
export function DomainColouring({
  grid,
  levelLines = false,
}: {
  grid: ComplexGrid;
  levelLines?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext?.("2d");
    if (!canvas || !ctx) return;
    const pixels = domainColourPixels(grid, levelLines);
    const image = ctx.createImageData(grid.width, grid.height);
    image.data.set(pixels);
    ctx.putImageData(image, 0, 0);
  }, [grid, levelLines]);
  return (
    <canvas
      ref={ref}
      width={grid.width}
      height={grid.height}
      data-testid="domain-colouring"
      aria-hidden="true"
      className="absolute inset-0 h-full w-full"
    />
  );
}
