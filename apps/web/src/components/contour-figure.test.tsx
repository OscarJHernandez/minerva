import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { contourCsv } from "@/lib/plot-export";
import { contourResult } from "@/test/plot-fixtures";
import { PlotCard } from "./chat/plot-card";

describe("ContourFigure", () => {
  it("draws one closed path per probability, labelled, over a heatmap", () => {
    render(<PlotCard result={contourResult} />);
    const paths = screen.getAllByTestId("contour-path");
    expect(paths).toHaveLength(2);
    for (const p of paths) expect(p.getAttribute("d")?.trim().endsWith("Z")).toBe(true);
    const labels = screen.getAllByTestId("contour-label").map((l) => l.textContent);
    expect(labels).toEqual(["p = 0.5", "p = 0.9"]);
    expect(screen.getByTestId("heatmap").querySelectorAll("rect").length).toBeGreaterThan(5);
    expect(screen.getAllByTestId("contour-axis")).toHaveLength(4);
  });

  it("uses one scale for x and y: a circle's path is as wide as it is tall", () => {
    const circle = {
      ...contourResult,
      contours: [
        {
          ...contourResult.contours![0]!,
          polyline: [
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, -1],
            [1, 0],
          ] as [number, number][],
        },
      ],
      contour_view: {
        ...contourResult.contour_view!,
        x_lower: -2,
        x_upper: 2,
        y_lower: -1,
        y_upper: 1,
      },
    };
    render(<PlotCard result={circle} />);
    const d = screen.getByTestId("contour-path").getAttribute("d") ?? "";
    const nums = d.match(/-?\d+(\.\d+)?/g)!.map(Number);
    const xs = nums.filter((_, i) => i % 2 === 0);
    const ys = nums.filter((_, i) => i % 2 === 1);
    expect(Math.max(...xs) - Math.min(...xs)).toBeCloseTo(Math.max(...ys) - Math.min(...ys), 0);
  });

  it("lists every contour with its level, half-lengths and directions, and says who chose the window", () => {
    render(<PlotCard result={contourResult} />);
    const list = screen.getByTestId("contour-list");
    expect(within(list).getAllByRole("listitem")).toHaveLength(2);
    expect(list).toHaveTextContent(/p = 0\.5.*half-lengths.*along \(0\.707107, 0\.707107\)/);
    expect(list).toHaveTextContent(/probability outside it 0\.5/);
    expect(screen.getByTestId("chosen-window")).toBeInTheDocument();
    expect(screen.getByTestId("contour-checks")).toHaveTextContent(/enclosed probability: passed/);
    expect(screen.getByTestId("not-a-proof")).toHaveTextContent(/not a proof/);
    expect(document.body.textContent).not.toMatch(/proved|verified/i);
  });

  it("exports the polylines as CSV", () => {
    const csv = contourCsv(contourResult).trim().split("\n");
    expect(csv[0]).toBe("probability,c,vertex,x,y");
    expect(csv).toHaveLength(1 + 2 * 17);
    expect(csv[1]?.startsWith("0.5,")).toBe(true);
  });

  it("shows no picture and says so when the contours were refused", () => {
    render(
      <PlotCard
        result={{
          status: "unsupported",
          reason: "probability_missing",
          message: "",
          curves: [],
          duration_ms: 1,
        }}
      />,
    );
    expect(screen.getByTestId("refusal")).toHaveTextContent(/Give them; Minerva has no default/);
    expect(screen.queryByTestId("contour-svg")).not.toBeInTheDocument();
  });
});
