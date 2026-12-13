import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { contourResult, poissonResult, sinResult } from "@/test/plot-fixtures";
import { PlotCard } from "./chat/plot-card";

function stubRect(el: Element) {
  el.getBoundingClientRect = () =>
    ({ left: 0, top: 0, width: 520, height: 300, right: 520, bottom: 300, x: 0, y: 0 }) as DOMRect;
}

describe("plot zoom and hover", () => {
  it("reads a value with the arrow keys and names the sample", () => {
    render(<PlotCard result={sinResult} />);
    const svg = screen.getByTestId("plot-svg");
    expect(screen.getByTestId("plot-readout")).toHaveTextContent(/arrow keys/);
    fireEvent.keyDown(svg, { key: "ArrowRight" });
    expect(screen.getByTestId("plot-cursor")).toBeInTheDocument();
    expect(screen.getByTestId("plot-readout").textContent).toMatch(/x = .*, value = /);
  });

  it("zooms with + and -, and resets", () => {
    render(<PlotCard result={sinResult} />);
    const svg = screen.getByTestId("plot-svg");
    const reset = screen.getByRole("button", { name: "Reset" });
    expect(reset).toBeDisabled();
    const ticks = () => screen.getByTestId("plot-svg").textContent;
    const before = ticks();
    fireEvent.keyDown(svg, { key: "+" });
    expect(reset).toBeEnabled();
    expect(ticks()).not.toBe(before);
    fireEvent.click(screen.getByRole("button", { name: "Zoom out" }));
    fireEvent.click(reset);
    expect(reset).toBeDisabled();
    expect(ticks()).toBe(before);
  });

  it("zooms to a dragged box (mouse)", () => {
    render(<PlotCard result={sinResult} />);
    const svg = screen.getByTestId("plot-svg");
    stubRect(svg);
    const before = svg.textContent;
    fireEvent.pointerDown(svg, { clientX: 150, clientY: 60, pointerType: "mouse", pointerId: 1 });
    fireEvent.pointerMove(svg, { clientX: 300, clientY: 200, pointerType: "mouse", pointerId: 1 });
    expect(screen.getByTestId("zoom-box")).toBeInTheDocument();
    fireEvent.pointerUp(svg, { pointerId: 1 });
    expect(screen.queryByTestId("zoom-box")).toBeNull();
    expect(svg.textContent).not.toBe(before);
  });

  it("reads a mass function's value at its point", () => {
    render(<PlotCard result={poissonResult} />);
    fireEvent.keyDown(screen.getByTestId("plot-svg"), { key: "ArrowRight" });
    expect(screen.getByTestId("plot-readout").textContent).toMatch(/probability = /);
  });

  it("offers a PNG next to SVG and CSV", () => {
    render(<PlotCard result={sinResult} />);
    expect(screen.getByRole("button", { name: "Download PNG" })).toBeInTheDocument();
  });
});

describe("contour zoom and hover", () => {
  it("reads the engine's grid density under the pointer and keeps equal scale when zooming", () => {
    render(<PlotCard result={contourResult} />);
    const svg = screen.getByTestId("contour-svg");
    stubRect(svg);
    fireEvent.pointerMove(svg, { clientX: 260, clientY: 150 });
    expect(screen.getByTestId("plot-readout").textContent).toMatch(/Grid cell at x = .*density/);
    expect(screen.getByTestId("contour-cursor")).toBeInTheDocument();
    const before = screen.getAllByTestId("contour-path")[0]!.getAttribute("d");
    fireEvent.keyDown(svg, { key: "+" });
    expect(screen.getAllByTestId("contour-path")[0]!.getAttribute("d")).not.toBe(before);
    fireEvent.keyDown(svg, { key: "0" });
    expect(screen.getAllByTestId("contour-path")[0]!.getAttribute("d")).toBe(before);
  });

  it("offers a PNG", () => {
    render(<PlotCard result={contourResult} />);
    expect(screen.getByRole("button", { name: "Download PNG" })).toBeInTheDocument();
  });
});
