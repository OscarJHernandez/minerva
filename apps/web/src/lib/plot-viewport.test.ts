import { describe, expect, it } from "vitest";
import {
  gridValueAt,
  nearestByX,
  orderedDomain,
  panDomain,
  scaleDomain,
  stops,
} from "./plot-viewport";

describe("plot viewport", () => {
  it("zooms about the middle or a chosen point", () => {
    expect(scaleDomain([-2, 2], 0.5)).toEqual([-1, 1]);
    expect(scaleDomain([0, 4], 0.5, 0)).toEqual([0, 2]);
    expect(scaleDomain([-1, 1], 2)).toEqual([-2, 2]);
  });
  it("pans by a fraction of the width", () => {
    expect(panDomain([0, 4], 0.25)).toEqual([1, 5]);
    expect(panDomain([0, 4], -0.5)).toEqual([-2, 2]);
  });
  it("accepts a dragged box only if it has a width", () => {
    expect(orderedDomain(3, 1, 0.5)).toEqual([1, 3]);
    expect(orderedDomain(1, 1.1, 0.5)).toBeNull();
    expect(orderedDomain(NaN, 1, 0.5)).toBeNull();
  });
  it("finds the nearest sample and the keyboard stops", () => {
    const s: Array<[number, number]> = [
      [0, 1],
      [1, 5],
      [3, 2],
    ];
    expect(nearestByX(s, 2.6)).toEqual([3, 2]);
    expect(nearestByX([], 1)).toBeNull();
    expect(
      stops([
        s,
        [
          [1, 0],
          [2, 0],
        ],
      ]),
    ).toEqual([0, 1, 2, 3]);
  });
  it("reads the engine's own grid cell, never an interpolation", () => {
    const v = [
      [1, 2],
      [3, 4],
    ];
    expect(gridValueAt([0, 1], [0, 1], v, 0.9, 0.1)).toEqual({ x: 1, y: 0, value: 2 });
    expect(gridValueAt([], [], [], 0, 0)).toBeNull();
  });
});
