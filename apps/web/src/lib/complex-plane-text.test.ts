import { describe, expect, it } from "vitest";
import type { ComplexPlaneArgs, ContourSpec } from "./complex-plane-types";
import {
  contourToText,
  evalComplex,
  evalReal,
  literalPoint,
  pointText,
  parseText,
  plan,
  requestToText,
  roundSpec,
  sentencesOf,
  withContour,
  withPolygonClosed,
  withPolygonPoint,
  withMarkedPoint,
  withValuePoint,
} from "./complex-plane-text";

const contourOf = (line: string) => parseText(line).contour;

describe("numbers", () => {
  it("reads reals, pi, i and arithmetic", () => {
    expect(evalReal("2*pi")).toBeCloseTo(2 * Math.PI, 12);
    expect(evalReal("-pi/2")).toBeCloseTo(-Math.PI / 2, 12);
    expect(evalReal("2pi")).toBeCloseTo(2 * Math.PI, 12);
    expect(evalComplex("1+2i")).toEqual([1, 2]);
    expect(evalComplex("-i")).toEqual([0, -1]);
    expect(evalComplex("(1+i)*(1-i)")).toEqual([2, 0]);
    expect(evalComplex("1/i")).toEqual([0, -1]);
    expect(evalReal("i")).toBeNull();
  });
  it("refuses what is not a number", () => {
    for (const bad of ["", "abc", "1+", "(1", "1/0", "2 3", "sin(1)", "1;2"]) {
      expect(evalComplex(bad)).toBeNull();
    }
  });
});

describe("parseText: statements", () => {
  it("reads the example of the grammar, one statement per line or after a semicolon", () => {
    const m = parseText(
      [
        "f = 1/(z^2+1)",
        "a = 2; window -3..3, -2.5..2.5",
        "resolution 96  # a coarse picture",
        "cut pow 2*pi; cut log -1.5",
        "contour |z - i| = 1",
        "integrate",
        "residue at 0 terms 3",
        "levels",
      ].join("\n"),
    );
    expect(m.problems).toEqual([]);
    expect(m.expression).toBe("1/(z^2+1)");
    expect(m.format).toBe("text");
    expect(m.parameters).toEqual({ a: "2" });
    expect(m.window).toEqual({ re: [-3, 3], im: [-2.5, 2.5] });
    expect(m.resolution).toBe(96);
    expect(m.branchCuts).toEqual({ pow: "2*pi", log: -1.5 });
    expect(m.contour?.spec).toEqual({ kind: "circle", center: [0, 1], radius: 1 });
    expect(m.integrate).toBe(true);
    expect(m.levels).toBe(true);
    expect(m.residues).toEqual([{ line: 7, point: [0, 0], exact: ["0", "0"], terms: 3 }]);
  });

  it("reads a formula with a backslash as LaTeX", () => {
    expect(parseText("f = \\frac{1}{z^2+1}").format).toBe("latex");
    expect(parseText("f(z) = 1/z").expression).toBe("1/z");
  });

  it("names every unreadable line instead of guessing", () => {
    const m = parseText("f = 1/z\nplease draw it\nwindow -3..3\nresolution 5\nb = two\nresidue 0");
    const text = sentencesOf(m).join("\n");
    expect(text).toMatch(/Line 2: “please draw it” is not a statement I read/);
    expect(text).toMatch(/Line 3: window needs two ranges/);
    expect(text).toMatch(/Line 4: resolution is a whole number from 32 to 320/);
    expect(text).toMatch(/Line 5: b = “two”/);
    expect(text).toMatch(/Line 6: residue needs a point/);
  });

  it("names the missing pieces of a request and never fills them in", () => {
    expect(sentencesOf(parseText("window -3..3, -3..3")).join()).toMatch(
      /Write the function first/,
    );
    const noWindow = parseText("f = 1/z");
    expect(sentencesOf(noWindow).join()).toMatch(/needs a window, and you choose the region/);
    expect(plan(noWindow).picture).toBeNull();
    const noContour = parseText("f = 1/z\nwindow -1..1, -1..1\nintegrate");
    expect(sentencesOf(noContour).join()).toMatch(/integrate needs a contour/);
    expect(plan(noContour).analyses).toEqual([]);
    expect(sentencesOf(parseText("")).length).toBe(0);
  });

  it("refuses window ends out of order and a second f or contour", () => {
    expect(parseText("window 3..-3, -1..1").problems[0]!.message).toMatch(/lower end/);
    expect(parseText("f = 1/z\nf = 2/z").problems[0]!.message).toMatch(/twice/);
    expect(parseText("contour |z| = 1\ncontour |z| = 2").problems[0]!.message).toMatch(
      /one contour/,
    );
  });
});

describe("value at", () => {
  it("sends a typed point as its own digits, so none is lost to a 17-digit number", () => {
    const m = parseText("f = zeta(z)\nvalue at 0.5+14.134725141734693790i\nresidue at 1");
    const [value, residue] = [
      plan(m).analyses.find((a) => a.kind === "value")!,
      plan(m).analyses.find((a) => a.kind === "residue")!,
    ];
    expect(value.args.point).toEqual(["0.5", "14.134725141734693790"]);
    expect(residue.args.point).toEqual(["1", "0"]);
    expect(requestToText(value.args)).toContain("value at 0.5+14.134725141734693790i");
  });

  it("reads the plain literals and leaves expressions to the number reader", () => {
    expect(literalPoint("3i")).toEqual(["0", "3"]);
    expect(literalPoint("-i")).toEqual(["0", "-1"]);
    expect(literalPoint("1 - 2*i")).toEqual(["1", "-2"]);
    expect(literalPoint("+2.5e-3")).toEqual(["2.5e-3", "0"]);
    expect(literalPoint("pi/2 + i")).toBeNull();
    expect(literalPoint("2*3i")).toBeNull();
    expect(pointText([0.5, 14.1], ["0.5", "14.134725141734693790"])).toBe(
      "0.5+14.134725141734693790i",
    );
    expect(pointText(["0", "-1"])).toBe("-i");
    // an expression still goes to the engine as a number pair
    expect(plan(parseText("f = 1/z\nvalue at pi/2")).analyses[0]!.args.point).toEqual([
      Math.PI / 2,
      0,
    ]);
  });

  it("reads several value statements and plans one engine request for each", () => {
    const m = parseText("f = zeta(z)\nvalue at 2; value at 0.5+14.135i\nwindow -1..1, -1..1");
    expect(m.problems).toEqual([]);
    expect(m.values).toEqual([
      { line: 2, point: [2, 0], exact: ["2", "0"] },
      { line: 2, point: [0.5, 14.135], exact: ["0.5", "14.135"] },
    ]);
    const p = plan(m);
    const vals = p.analyses.filter((a) => a.kind === "value");
    expect(vals.map((a) => a.args.action)).toEqual(["value", "value"]);
    expect(vals[1]!.args.point).toEqual(["0.5", "14.135"]);
  });

  it("names a point it cannot read and leaves a symbol called value alone", () => {
    const m = parseText("f = 1/z\nvalue at two\nvalue = 3");
    expect(m.problems).toHaveLength(1);
    expect(m.problems[0]!.message).toMatch(/value: The point/);
    expect(m.parameters).toEqual({ value: "3" });
    expect(parseText("value 2").problems[0]!.message).toMatch(/not a statement I read/);
  });

  it("round trips through requestToText", () => {
    const args: ComplexPlaneArgs = {
      expression: "zeta(z)",
      variable: "z",
      format: "text",
      action: "value",
      point: ["0.5", "-1"],
    };
    const again = plan(parseText(requestToText(args))).analyses[0]!;
    expect(again.args).toEqual(args);
  });

  it("withValuePoint writes one line, rounded to three decimals, and a click replaces it", () => {
    const once = withValuePoint("f = zeta(z)\nwindow -1..1, -1..1", [0.123456, -2.98765]);
    expect(once).toContain("value at 0.123-2.988i");
    const twice = withValuePoint(once, [1, 0]);
    expect(twice.match(/value at/g)).toHaveLength(1);
    expect(twice).toContain("value at 1");
    expect(parseText(twice).values).toHaveLength(1);
  });
});

describe("withMarkedPoint", () => {
  it("keeps the engine's point to 12 digits and asks a pole for its residue, a zero for its value", () => {
    const base = "f = zeta(z)\nwindow -20..20, -5..30";
    const pole = withMarkedPoint(base, [1, 0], "pole");
    expect(pole).toContain("residue at 1");
    expect(parseText(pole).residues).toHaveLength(1);
    const zero = withMarkedPoint(base, [0.5, 14.134725141734694], "zero");
    expect(zero).toContain("value at 0.5+14.1347251417i");
    expect(zero).not.toContain("residue");
    const again = withMarkedPoint(zero, [-2, 0], "zero");
    expect(again.match(/value at/g)).toHaveLength(1);
    expect(again).toContain("value at -2");
  });
});

describe("parseText: contours", () => {
  it("reads circles with a centre in any form, and cw", () => {
    expect(contourOf("contour |z| = 2")?.spec).toEqual({
      kind: "circle",
      center: [0, 0],
      radius: 2,
    });
    expect(contourOf("contour |z + 1| = 0.5")?.spec).toMatchObject({ center: [-1, 0] });
    expect(contourOf("|z - (1+2i)| = 3 cw")?.spec).toEqual({
      kind: "circle",
      center: [1, 2],
      radius: 3,
      orientation: "cw",
    });
    expect(contourOf("contour |z - 2i| = 1")?.spec).toMatchObject({ center: [0, 2] });
  });

  it("names the missing radius of a circle", () => {
    const m = parseText("contour circle");
    expect(m.contour?.spec).toBeNull();
    expect(m.problems[0]!.message).toMatch(/needs a radius: write \|z - c\| = r/);
    expect(parseText("contour |z - i|").problems[0]!.message).toMatch(/needs a radius/);
  });

  it("reads each kind and names what is missing", () => {
    const specs: Record<string, string> = {
      arc: "contour arc |z| = 1 from 0 to pi",
      rectangle: "contour rectangle -2..2, -1..1",
      polygon: "contour polygon 0, 1, 1+i closed",
      semicircle: "contour semicircle upper center 0 radius 3",
      indented_semicircle: "contour indented upper over radius 5 indent 0 eps 0.1 indent 2 eps 0.2",
      keyhole: "contour keyhole radius 3 eps 0.2 cut 0 gap 0.02",
      wedge: "contour wedge radius 2 angle pi/3",
      dogbone: "contour dogbone a -1 b 1 eps 0.1 gap 0.01",
      bromwich: "contour bromwich c 1 height 40 close left radius 40",
      hankel: "contour hankel eps 0.1 length 4 cut pi",
      parametric: "contour z(t) = exp(I*t) for t in 0..2*pi closed",
    };
    for (const [kind, line] of Object.entries(specs)) {
      const m = parseText(line);
      expect(m.problems, line).toEqual([]);
      expect(m.contour?.spec?.kind, line).toBe(kind);
      expect(m.contour?.ready, line).toBe(true);
    }
    const kh = parseText("contour keyhole radius 3 eps 0.2");
    expect(kh.contour?.spec).toBeNull();
    expect(kh.problems[0]!.message).toMatch(/cut \(the angle of the cut, in radians\), gap/);
    expect(parseText("contour semicircle center 0 radius 1").problems[0]!.message).toMatch(
      /exactly one of upper or lower/,
    );
    expect(parseText("contour rectangle -2..2").problems[0]!.message).toMatch(/two ranges/);
    expect(parseText("contour wedge radius -1 angle 1").problems[0]!.message).toMatch(
      /do not describe a path/,
    );
    expect(parseText("contour indented upper over radius 5 indent 1").problems[0]!.message).toMatch(
      /needs a size/,
    );
  });

  it("accepts a bare polygon and an empty one that waits for clicks", () => {
    const m = parseText("polygon");
    expect(m.contour).toMatchObject({ bare: true, ready: false });
    expect(m.contour?.spec).toEqual({ kind: "polygon", points: [], closed: false });
    expect(sentencesOf(parseText("f = 1/z\nwindow -1..1, -1..1\npolygon 0")).join()).toMatch(
      /1 corner; it needs at least 2/,
    );
  });
});

describe("round trips", () => {
  const specs: ContourSpec[] = [
    { kind: "circle", center: [0, 1], radius: 1 },
    { kind: "circle", center: [-1.5, 0], radius: 2.25, orientation: "cw" },
    { kind: "circle", center: [1, -2], radius: 0.5 },
    { kind: "arc", center: [0, 0], radius: 2, theta_start: 0, theta_end: 3.1416 },
    { kind: "rectangle", re_lo: -2, re_hi: 2, im_lo: -1, im_hi: 1.5, orientation: "cw" },
    {
      kind: "polygon",
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
      closed: true,
    },
    {
      kind: "polygon",
      points: [
        [0, 0],
        [1.5, -0.5],
      ],
      closed: false,
    },
    { kind: "semicircle", center_re: 0.5, radius: 3, half: "lower", orientation: "cw" },
    {
      kind: "indented_semicircle",
      radius: 5,
      half: "upper",
      side: "under",
      indents: [
        { at: 0, eps: 0.1 },
        { at: -2, eps: 0.25 },
      ],
    },
    { kind: "keyhole", radius: 3, eps: 0.2, cut_angle: 0, gap: 0.02 },
    { kind: "wedge", radius: 2, angle: 1.0472 },
    { kind: "dogbone", a: -1, b: 1, eps: 0.1, gap: 0.01 },
    { kind: "bromwich", c: 1, height: 40, close: "none", orientation: "cw" },
    { kind: "bromwich", c: 1, height: 40, close: "left", radius: 40 },
    { kind: "hankel", eps: 0.1, length: 4, cut_angle: 3.1416, gap: 0.01 },
    { kind: "parametric", z_of_t: "exp(I*t)", t_lo: 0, t_hi: 6.2832, closed: true },
  ];
  it.each(specs.map((s, k) => [k, s.kind, s] as const))(
    "contour %i (%s) text -> spec -> text",
    (_k, _kind, spec) => {
      const text = contourToText(spec);
      const back = parseText(text);
      expect(back.problems, text).toEqual([]);
      expect(back.contour?.spec).toEqual(spec);
      expect(contourToText(back.contour!.spec!)).toBe(text);
    },
  );

  it("request -> text -> request, for a picture and for each question", () => {
    const base = {
      expression: "1/(z^2+a)",
      variable: "z",
      format: "text" as const,
      parameters: { a: "1" },
    };
    const picture: ComplexPlaneArgs = {
      ...base,
      action: "picture",
      window: { re: [-3, 3], im: [-2, 2] },
      resolution: 96,
      branch_cuts: { pow: "2*pi", log: -1.5 },
    };
    expect(plan(parseText(requestToText(picture))).picture?.args).toEqual(picture);
    const contour: ContourSpec = { kind: "circle", center: [0, 1], radius: 1 };
    for (const action of ["integrate", "contour"] as const) {
      const r: ComplexPlaneArgs = { ...base, action, contour };
      expect(plan(parseText(requestToText(r))).analyses.map((a) => a.args)).toEqual([r]);
    }
    const residue: ComplexPlaneArgs = {
      ...base,
      action: "residue",
      point: ["0", "1"],
      laurent_order: 3,
    };
    expect(plan(parseText(requestToText(residue))).analyses.map((a) => a.args)).toEqual([residue]);
  });
});

describe("editing the text", () => {
  it("replaces the contour line in place, keeps other lines, comments and statements", () => {
    const text = "f = 1/z\ncontour |z| = 1  # round\nintegrate";
    const next = withContour(text, { kind: "circle", center: [0, 0], radius: 2.5 });
    expect(next).toBe("f = 1/z\ncontour |z| = 2.5 # round\nintegrate");
    const semi = "f = 1/z; contour |z| = 1; integrate";
    expect(withContour(semi, { kind: "circle", center: [1, 0], radius: 1 })).toBe(
      "f = 1/z; contour |z - 1| = 1; integrate",
    );
  });

  it("appends a contour line when there is none", () => {
    expect(withContour("f = 1/z", { kind: "circle", center: [0, 0], radius: 1 })).toBe(
      "f = 1/z\ncontour |z| = 1\n",
    );
  });

  it("clicks append corners to the polygon line, start it, and close it", () => {
    let t = "f = 1/z\npolygon";
    t = withPolygonPoint(t, [0, 0]);
    t = withPolygonPoint(t, [1, 0]);
    t = withPolygonPoint(t, [1, 1]);
    expect(t).toBe("f = 1/z\npolygon 0, 1, 1+i");
    t = withPolygonClosed(t);
    expect(t).toBe("f = 1/z\npolygon 0, 1, 1+i closed");
    expect(withPolygonPoint(t, [5, 5])).toBe(t);
    expect(withPolygonPoint("f = 1/z", [0.5, -1])).toBe("f = 1/z\npolygon 0.5-i\n");
    // another contour is never overwritten by a click
    expect(withPolygonPoint("contour |z| = 1", [0, 0])).toBe("contour |z| = 1");
  });

  it("rounds what a drag writes", () => {
    const s = roundSpec({ kind: "circle", center: [0.123456789, 1], radius: 2.236067977 });
    expect(s).toEqual({ kind: "circle", center: [0.1235, 1], radius: 2.2361 });
    const p = roundSpec({ kind: "parametric", z_of_t: "exp(1.23456789*I*t)", t_lo: 0, t_hi: 1 });
    expect((p as { z_of_t: string }).z_of_t).toBe("exp(1.23456789*I*t)");
  });
});
