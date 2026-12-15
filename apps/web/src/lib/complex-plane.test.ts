import { describe, expect, it } from "vitest";
import type { ContourKind, ContourSpec, PlaneWindow } from "./complex-plane-types";
import {
  CONTOUR_KINDS,
  fieldsOf,
  framingWindow,
  readRequest,
  magnitudeFromByte,
  handlesOf,
  hitTest,
  moveHandle,
  niceTicks,
  reversed,
  samplePreset,
  setField,
  simplifyRdp,
  specIsValid,
  startingSpec,
  toPlane,
  toPx,
  windingNumber,
  formatComplex,
  readPoint,
} from "./complex-plane";

const W: PlaneWindow = { re: [-3, 3], im: [-3, 3] };
const view = { window: W, width: 600, height: 600 };

describe("coordinates", () => {
  it("maps the plane to pixels with Im pointing up, and back", () => {
    expect(toPx(view, -3, 3)).toEqual([0, 0]);
    expect(toPx(view, 3, -3)).toEqual([600, 600]);
    const [x, y] = toPx(view, 1.25, -0.5);
    const [re, im] = toPlane(view, x, y);
    expect(re).toBeCloseTo(1.25);
    expect(im).toBeCloseTo(-0.5);
  });

  it("gives nice ticks inside the window", () => {
    expect(niceTicks(-3, 3, 6)).toEqual([-3, -2, -1, 0, 1, 2, 3]);
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(1, 1)).toEqual([]);
  });
});

describe("windingNumber", () => {
  const circle = (r: number, ccw = true): [number, number][] => {
    const pts: [number, number][] = [];
    for (let k = 0; k <= 200; k++) {
      const a = ((ccw ? 1 : -1) * 2 * Math.PI * k) / 200;
      pts.push([r * Math.cos(a), r * Math.sin(a)]);
    }
    return pts;
  };

  it("is 1 inside a counter-clockwise loop, 0 outside and -1 clockwise", () => {
    expect(windingNumber(circle(1), [0.2, 0.1], true)).toBe(1);
    expect(windingNumber(circle(1), [2, 0], true)).toBe(0);
    expect(windingNumber(circle(1, false), [0, 0], true)).toBe(-1);
  });

  it("counts a path that goes round twice", () => {
    const twice = [...circle(1), ...circle(1)];
    expect(windingNumber(twice, [0, 0], true)).toBe(2);
  });

  it("is null for an open path and for a point on the path", () => {
    expect(windingNumber(circle(1), [0, 0], false)).toBeNull();
    expect(windingNumber(circle(1), [1, 0], true)).toBeNull();
  });
});

describe("simplifyRdp", () => {
  it("drops points on a line and keeps the corners", () => {
    const pts: [number, number][] = [
      [0, 0],
      [1, 0.001],
      [2, 0],
      [3, 0],
      [3, 3],
    ];
    expect(simplifyRdp(pts, 0.01)).toEqual([
      [0, 0],
      [3, 0],
      [3, 3],
    ]);
  });

  it("keeps everything when the tolerance is tiny and handles short input", () => {
    const pts: [number, number][] = [
      [0, 0],
      [1, 1],
      [2, 0],
    ];
    expect(simplifyRdp(pts, 1e-9)).toHaveLength(3);
    expect(simplifyRdp([[0, 0]], 1)).toEqual([[0, 0]]);
  });
});

describe("hitTest", () => {
  it("returns the nearest handle within the radius", () => {
    const hs = [
      { id: "a", re: 0, im: 0, label: "a" },
      { id: "b", re: 1, im: 0, label: "b" },
    ];
    const [x, y] = toPx(view, 1, 0);
    expect(hitTest(view, hs, x + 3, y + 2)?.id).toBe("b");
    expect(hitTest(view, hs, x + 100, y)).toBeNull();
  });
});

describe("presets", () => {
  it("every kind but parametric closes properly or is declared open", () => {
    const closedKinds: ContourKind[] = [
      "circle",
      "rectangle",
      "semicircle",
      "indented_semicircle",
      "keyhole",
      "wedge",
      "dogbone",
    ];
    for (const { kind } of CONTOUR_KINDS) {
      if (kind === "parametric" || kind === "polygon") continue;
      const spec = startingSpec(kind, W);
      expect(specIsValid(spec), kind).toBe(true);
      const s = samplePreset(spec);
      expect(s, kind).not.toBeNull();
      expect(s!.path.length, kind).toBeGreaterThan(10);
      for (const p of s!.path) expect(p.every(Number.isFinite), kind).toBe(true);
      if (closedKinds.includes(kind)) {
        const first = s!.path[0]!;
        const last = s!.path[s!.path.length - 1]!;
        expect(Math.hypot(first[0] - last[0], first[1] - last[1]), kind).toBeLessThan(1e-6);
        expect(s!.closed, kind).toBe(true);
      }
    }
  });

  it("circle: winding 1 inside, clockwise gives -1", () => {
    const spec: ContourSpec = { kind: "circle", center: [1, 0], radius: 2 };
    expect(windingNumber(samplePreset(spec)!.path, [1.2, 0.3], true)).toBe(1);
    const cw = { ...spec, orientation: "cw" as const };
    expect(windingNumber(samplePreset(cw)!.path, [1.2, 0.3], true)).toBe(-1);
  });

  it("rectangle, semicircle halves, wedge and bromwich arcs wind the right way", () => {
    expect(
      windingNumber(
        samplePreset({ kind: "rectangle", re_lo: -1, re_hi: 1, im_lo: -1, im_hi: 1 })!.path,
        [0, 0],
        true,
      ),
    ).toBe(1);
    for (const half of ["upper", "lower"] as const) {
      const s = samplePreset({ kind: "semicircle", center_re: 0, radius: 2, half })!;
      const inside: [number, number] = half === "upper" ? [0, 1] : [0, -1];
      const outside: [number, number] = half === "upper" ? [0, -1] : [0, 1];
      expect(windingNumber(s.path, inside, true), half).toBe(1);
      expect(windingNumber(s.path, outside, true), half).toBe(0);
    }
    const wedge = samplePreset({ kind: "wedge", radius: 2, angle: Math.PI / 3 })!;
    expect(windingNumber(wedge.path, [1, 0.5], true)).toBe(1);
    expect(windingNumber(wedge.path, [1, -0.5], true)).toBe(0);
    const left = samplePreset({ kind: "bromwich", c: 0.5, height: 3, close: "left" })!;
    expect(windingNumber(left.path, [-1, 0], true)).toBe(1);
    expect(windingNumber(left.path, [3, 0], true)).toBe(0);
    const right = samplePreset({ kind: "bromwich", c: 0.5, height: 3, close: "right" })!;
    expect(windingNumber(right.path, [2, 0], true)).toBe(-1);
  });

  it("indented semicircle leaves the indent points on the side the user chose", () => {
    const base = {
      kind: "indented_semicircle" as const,
      radius: 3,
      half: "upper" as const,
      indents: [{ at: 0, eps: 0.2 }],
    };
    const over = samplePreset({ ...base, side: "over" })!;
    const under = samplePreset({ ...base, side: "under" })!;
    expect(windingNumber(over.path, [0, 0], true)).toBe(0);
    expect(windingNumber(under.path, [0, 0], true)).toBe(1);
    expect(windingNumber(over.path, [0, 1], true)).toBe(1);
  });

  it("keyhole and dogbone enclose what they should", () => {
    const key = samplePreset({ kind: "keyhole", radius: 3, eps: 0.3, cut_angle: 0, gap: 0.02 })!;
    expect(windingNumber(key.path, [-1.5, 0.5], true)).toBe(1);
    expect(windingNumber(key.path, [0.01, 0], true)).toBe(0); // the hole around the origin
    expect(windingNumber(key.path, [5, 0], true)).toBe(0);
    const dog = samplePreset({ kind: "dogbone", a: -1, b: 1, eps: 0.3, gap: 0.02 })!;
    expect(windingNumber(dog.path, [0, 0.01], true)).toBe(1); // inside the strip beside the cut
    expect(windingNumber(dog.path, [0, 1], true)).toBe(0);
    expect(windingNumber(dog.path, [-1, 0], true)).toBe(1);
  });

  it("hankel runs once round the origin without closing", () => {
    const s = samplePreset({ kind: "hankel", eps: 0.3, length: 3, cut_angle: Math.PI })!;
    expect(s.closed).toBe(false);
    expect(s.path[0]![0]).toBeLessThan(-2.9);
  });

  it("refuses numbers that describe no contour", () => {
    expect(samplePreset({ kind: "circle", center: [0, 0], radius: 0 })).toBeNull();
    expect(
      samplePreset({ kind: "keyhole", radius: 1, eps: 0.1, cut_angle: 0, gap: 0.5 }),
    ).toBeNull();
    expect(samplePreset({ kind: "parametric", z_of_t: "t", t_lo: 0, t_hi: 1 })).toBeNull();
  });
});

describe("handles and fields", () => {
  it("dragging a circle's radius handle sets the radius", () => {
    const spec: ContourSpec = { kind: "circle", center: [1, 1], radius: 1 };
    const next = moveHandle(spec, "radius", 4, 5);
    expect(next).toMatchObject({ kind: "circle", radius: 5, center: [1, 1] });
    expect(moveHandle(spec, "center", 0, 0)).toMatchObject({ center: [0, 0] });
  });

  it("every handle of every preset round-trips: moving it to where it is changes nothing", () => {
    for (const { kind } of CONTOUR_KINDS) {
      if (kind === "parametric") continue;
      const spec = startingSpec(kind, W);
      for (const h of handlesOf(spec)) {
        const next = moveHandle(spec, h.id, h.re, h.im);
        for (const k of Object.keys(spec)) {
          const a = (spec as Record<string, unknown>)[k];
          const b = (next as Record<string, unknown>)[k];
          if (typeof a === "number") expect(b as number, `${kind}.${h.id}.${k}`).toBeCloseTo(a, 6);
        }
      }
    }
  });

  it("a polygon has one handle per vertex and moves only that one", () => {
    const spec: ContourSpec = {
      kind: "polygon",
      closed: true,
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
    };
    expect(handlesOf(spec).map((h) => h.id)).toEqual(["v0", "v1", "v2"]);
    const next = moveHandle(spec, "v1", 2, 2);
    expect(next).toMatchObject({
      points: [
        [0, 0],
        [2, 2],
        [1, 1],
      ],
    });
  });

  it("typed fields mirror the handles and set the spec", () => {
    const spec: ContourSpec = { kind: "circle", center: [1, 2], radius: 3 };
    expect(fieldsOf(spec).map((f) => [f.key, f.value])).toEqual([
      ["center_re", 1],
      ["center_im", 2],
      ["radius", 3],
    ]);
    expect(setField(spec, "center_im", -4)).toMatchObject({ center: [1, -4] });
    expect(setField(spec, "radius", 0.5)).toMatchObject({ radius: 0.5 });
    const ind = startingSpec("indented_semicircle", W);
    expect(setField(ind, "eps0", 0.07)).toMatchObject({ indents: [{ eps: 0.07 }] });
  });

  it("reversing flips orientation, and a polygon's vertex order", () => {
    expect(reversed({ kind: "circle", center: [0, 0], radius: 1 })).toMatchObject({
      orientation: "cw",
    });
    expect(
      reversed({ kind: "circle", center: [0, 0], radius: 1, orientation: "cw" }),
    ).toMatchObject({ orientation: "ccw" });
    expect(
      reversed({
        kind: "polygon",
        closed: true,
        points: [
          [0, 0],
          [1, 0],
          [1, 1],
        ],
      }),
    ).toMatchObject({
      points: [
        [1, 1],
        [1, 0],
        [0, 0],
      ],
    });
  });
});

describe("magnitudeFromByte", () => {
  it("inverts the engine's rule byte = round(255 * (2/pi) * atan(log1p|f| / 2))", () => {
    for (const f of [0.1, 1, 3, 50]) {
      const byte = Math.round(255 * (2 / Math.PI) * Math.atan(Math.log1p(f) / 2));
      expect(magnitudeFromByte(byte)!).toBeGreaterThan(f * 0.85);
      expect(magnitudeFromByte(byte)!).toBeLessThan(f * 1.15 + 0.05);
    }
    expect(magnitudeFromByte(0)).toBe(0);
    expect(magnitudeFromByte(255)).toBeNull();
  });
});

describe("round-off and arrows", () => {
  it("shows a component below 1e-25 of the value as 0", async () => {
    const { formatComplex, complexLatex, tidyComplex } = await import("./complex-plane");
    expect(tidyComplex(-3.37e-34, -0.5)).toEqual([0, -0.5]);
    expect(formatComplex(-3.37e-34, -0.5)).not.toMatch(/e-/);
    expect(formatComplex(0, -1.57e-31)).toBe("0 + 0i");
    expect(complexLatex(0, -1.57e-31)).toBe("0");
    expect(formatComplex(1e-20, 1)).toMatch(/e-20/); // a small but real component stays
  });

  it("places arrowheads evenly by arc length", async () => {
    const { arrowsAlong } = await import("./complex-plane");
    const path: [number, number][] = [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
      [0, 0],
    ];
    const heads = arrowsAlong(path, 4);
    expect(heads).toHaveLength(4);
    expect(heads[0]!.at[1]).toBeCloseTo(0);
    expect(heads[0]!.dir).toEqual([1, 0]);
    expect(heads[1]!.dir).toEqual([0, 1]);
  });
});

describe("readRequest and framingWindow", () => {
  it("reads the numbers of a stored request as numbers and keeps the user's text", () => {
    const stored = {
      action: "integrate",
      expression: "1/(z**2+a)",
      parameters: { a: "2" },
      window: { re: ["-3", "3"], im: ["-3", "3"] },
      contour: { kind: "circle", center: ["0", "1"], radius: "1.5" },
      branch_cuts: { pow: "2*pi" },
    } as unknown as Parameters<typeof readRequest>[0];
    const r = readRequest(stored)!;
    expect(r.window).toEqual({ re: [-3, 3], im: [-3, 3] });
    expect(r.contour).toMatchObject({ center: [0, 1], radius: 1.5 });
    expect(r.parameters).toEqual({ a: "2" });
    expect(r.branch_cuts).toEqual({ pow: "2*pi" });
  });

  it("drops a window that is not two ordered pairs of numbers", () => {
    const bad = { action: "picture", expression: "z", window: { re: ["a", "3"], im: [0, 1] } };
    expect(
      readRequest(bad as unknown as Parameters<typeof readRequest>[0])!.window,
    ).toBeUndefined();
  });

  it("frames a contour and its points with room around them", () => {
    const w = framingWindow(
      [
        [-1, 0],
        [1, 0],
        [1, 2],
      ],
      [{ re: 0, im: -1 }],
    )!;
    expect(w.re[0]).toBeLessThan(-1);
    expect(w.re[1]).toBeGreaterThan(1);
    expect(w.im[0]).toBeLessThan(-1);
    expect(w.im[1]).toBeGreaterThan(2);
    expect(framingWindow([], [])).toBeNull();
    const dot = framingWindow([[1, 1]], [])!;
    expect(dot.re[1] - dot.re[0]).toBeGreaterThan(0);
  });
});

describe("readRequest: points the model sent as one number", () => {
  it("reads a centre of 0 as the pair [0, 0] and drops a contour whose point is text", async () => {
    const { readRequest } = await import("./complex-plane");
    const one = readRequest({
      action: "integrate",
      expression: "exp(z)/z**3",
      contour: { kind: "circle", center: 0, radius: 1 },
    } as never);
    expect((one!.contour as { center: unknown }).center).toEqual([0, 0]);
    const text = readRequest({
      action: "integrate",
      expression: "1/z",
      contour: { kind: "circle", center: "2+i", radius: 1 },
    } as never);
    expect(text!.contour).toBeUndefined();
  });
});

describe("readPoint", () => {
  it("labels a point as written, never rounded, and draws it where a position is known", () => {
    expect(readPoint("0.5+14.1347*I", [0.5, 14.1347])).toEqual({
      at: [0.5, 14.1347],
      label: "0.5 + 14.1347i",
    });
    // the live-QA card: a text point with no number beside it gave "0 + NaNi"
    const text = readPoint("0.5+14.1347*I", null);
    expect(text.at).toBeNull();
    expect(text.label).toBe("0.5 + 14.1347i");
    expect(text.label).not.toMatch(/NaN/);
    expect(readPoint([2, -1]).label).toBe(formatComplex(2, -1, 15));
    expect(readPoint(3).at).toEqual([3, 0]);
    expect(readPoint(["1/2", "14.1347"], [0.5, 14.1347]).label).toBe("1/2 + 14.1347i");
    expect(readPoint(["0.5", "-14.134725141734693790"]).label).toBe("0.5 - 14.134725141734693790i");
    expect(readPoint(["1", "pi/2"]).label).toBe("1 + (pi/2)i");
  });
});
