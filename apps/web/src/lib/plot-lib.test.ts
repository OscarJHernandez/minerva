import { describe, expect, it } from "vitest";
import { poleResult, poissonResult, sinResult } from "@/test/plot-fixtures";
import { buildPlotRequest, BLANK_PLOT_FORM } from "./plot-form";
import { curvePoints, formatValue, plotCsv } from "./plot-export";
import { plotRequestFromStatistics } from "./plot-request";
import { plotView } from "./plot-view";

describe("plotCsv", () => {
  it("has one row per sampled point and none for a gap", () => {
    const rows = plotCsv(poleResult).trim().split("\n");
    expect(rows[0]).toBe("curve,kind,x,y");
    expect(rows).toHaveLength(1 + 6);
    expect(rows.some((r) => r.split(",")[2] === "0")).toBe(false);
  });
  it("lists the mass points of a discrete family and quotes a label with a comma", () => {
    const rows = plotCsv(poissonResult).trim().split("\n");
    expect(rows).toHaveLength(1 + 4);
    expect(rows[1]).toBe("Poisson(lam = 2),mass,0,0.135");
    const commas = {
      ...sinResult,
      curves: [{ ...sinResult.curves[0]!, label: "a, b" }],
    };
    expect(plotCsv(commas).split("\n")[1]).toMatch(/^"a, b",function,/);
  });
  it("reads points the way the drawing does", () => {
    expect(curvePoints(sinResult.curves[0]!)).toHaveLength(4);
  });
});

describe("formatValue", () => {
  it("is short and never says NaN", () => {
    expect(formatValue(0)).toBe("0");
    expect(formatValue(0.5)).toBe("0.5");
    expect(formatValue(Number.NaN)).toBe("");
    expect(formatValue(1e-6)).toBe("1.0000e-6");
  });
});

describe("plotView", () => {
  it("shows the window on x and starts a density at zero", () => {
    const view = plotView(poissonResult.curves);
    expect(view.xDomain).toEqual([0, 8]);
    expect(view.yDomain[0]).toBeLessThanOrEqual(0);
    expect(view.clipped).toBe(false);
  });
  it("cuts the view beside a pole instead of letting it dominate", () => {
    const wild = {
      ...poleResult,
      curves: [
        {
          ...poleResult.curves[0]!,
          segments: [
            Array.from({ length: 20 }, (_, i): [number, number] => [-1 + i / 40, -1 - i]),
            [
              [0.01, 1e6] as [number, number],
              ...Array.from({ length: 20 }, (_, i): [number, number] => [0.1 + i / 40, 20 - i]),
            ],
          ],
        },
      ],
    };
    const view = plotView(wild.curves);
    expect(view.clipped).toBe(true);
    expect(view.yDomain[1]).toBeLessThan(1e3);
  });
});

describe("buildPlotRequest", () => {
  it("needs the expression and both ends of the window: nothing is defaulted", () => {
    expect(buildPlotRequest(BLANK_PLOT_FORM)).toMatchObject({ ok: false });
    const noWindow = buildPlotRequest({ ...BLANK_PLOT_FORM, expression: "sin(x)" });
    expect(noWindow).toMatchObject({ ok: false });
    expect((noWindow as { error: string }).error).toMatch(/does not choose/);
  });
  it("builds the call the tool takes", () => {
    const built = buildPlotRequest({
      ...BLANK_PLOT_FORM,
      expression: " sin(x) ",
      lower: "0",
      upper: "6",
    });
    expect(built).toEqual({
      ok: true,
      args: {
        curves: [{ expression: "sin(x)", variable: "x", format: "text" }],
        window: { lower: "0", upper: "6" },
      },
    });
  });
});

describe("plotRequestFromStatistics", () => {
  const ok = { family: "normal", parameters: { mu: "0", sigma: "1" } };
  it("plots a moments result whose parameters are all numbers, with no window", () => {
    expect(plotRequestFromStatistics(ok, "moments", "ok")).toEqual({
      curves: [{ family: "normal", parameters: { mu: "0", sigma: "1" } }],
    });
    expect(
      plotRequestFromStatistics(
        { family: "poisson", parameters: { lam: "1/2" }, parametrization: "default" },
        "moments",
        "ok",
      ),
    ).toMatchObject({ curves: [{ parametrization: "default" }] });
  });
  it("offers nothing for a symbolic parameter, another action, a refusal or no request", () => {
    expect(
      plotRequestFromStatistics({ ...ok, parameters: { mu: "mu", sigma: "1" } }, "moments", "ok"),
    ).toBeNull();
    expect(plotRequestFromStatistics(ok, "mle", "ok")).toBeNull();
    expect(plotRequestFromStatistics(ok, "moments", "unsupported")).toBeNull();
    expect(plotRequestFromStatistics(undefined, "moments", "ok")).toBeNull();
    expect(
      plotRequestFromStatistics({ family: "normal", parameters: {} }, "moments", "ok"),
    ).toBeNull();
  });
});
