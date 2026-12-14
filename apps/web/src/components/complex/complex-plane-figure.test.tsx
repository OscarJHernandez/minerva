import { fireEvent, render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { GRID, INTEGRATE, PICTURE } from "./__fixtures__/complex-fixtures";
import { ComplexPlaneFigure } from "./complex-plane-figure";

const W = { re: [-3, 3] as [number, number], im: [-3, 3] as [number, number] };
// the plot is 600 x 600 inside a margin of 62 left and 10 top (viewBox pixels; jsdom has no layout)
const clientOf = (re: number, im: number) => ({
  clientX: 62 + ((re + 3) / 6) * 600,
  clientY: 10 + ((3 - im) / 6) * 600,
});

describe("ComplexPlaneFigure", () => {
  beforeEach(() => {
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });

  it("draws a marker of each kind with its order, and the cuts dashed", () => {
    render(
      <ComplexPlaneFigure
        window={W}
        points={[
          { kind: "pole", re: 1, im: 1, order: 2 },
          { kind: "zero", re: -1, im: 1 },
          { kind: "essential", re: 0, im: -1 },
          { kind: "branch_point", re: 2, im: -2 },
        ]}
        cuts={[{ from: [0, 0], to: [-3, 0], function_latex: "\\log z" }]}
      />,
    );
    const marks = screen.getAllByTestId("point-marker");
    expect(marks.map((m) => m.getAttribute("data-kind"))).toEqual([
      "pole",
      "zero",
      "essential",
      "branch_point",
    ]);
    expect(within(marks[0]!).getByText("2")).toBeInTheDocument();
    const cut = screen.getByTestId("cut");
    expect(cut.querySelector("line[stroke-dasharray]")).not.toBeNull();
    expect(screen.getByTestId("axis-re")).toBeInTheDocument();
  });

  it("draws the engine's contour with arrows and winding badges, and calls a preview a preview", () => {
    const { rerender } = render(
      <ComplexPlaneFigure
        window={W}
        grid={PICTURE.grid}
        points={PICTURE.points}
        path={INTEGRATE.path}
        arrows={INTEGRATE.arrows}
        winding={[
          { point_index: 0, n: 1 },
          { point_index: 1, n: 0 },
        ]}
      />,
    );
    expect(screen.getByTestId("contour-path")).toBeInTheDocument();
    expect(screen.getAllByTestId("contour-arrow")).toHaveLength(4);
    const badges = screen.getAllByTestId("winding-badge");
    expect(badges.map((b) => b.querySelector("text")?.textContent)).toEqual(["1", "0"]);
    expect(badges[0]).toHaveAttribute("data-preview", "false");
    rerender(
      <ComplexPlaneFigure
        window={W}
        points={PICTURE.points}
        previewPath={INTEGRATE.path}
        winding={[{ point_index: 0, n: 1, preview: true }]}
      />,
    );
    expect(screen.queryByTestId("contour-path")).not.toBeInTheDocument();
    expect(screen.getByTestId("preview-path")).toBeInTheDocument();
    expect(screen.getByTestId("winding-badge")).toHaveAttribute("data-preview", "true");
    expect(screen.getByTestId("winding-badge").querySelector("text")?.textContent).toContain("~");
  });

  it("reads z and the phase and level of f from the grid under the pointer, and says where it is undefined", () => {
    render(<ComplexPlaneFigure window={{ re: [-3, 3], im: [-2, 2] }} grid={GRID} />);
    const svg = screen.getByRole("img");
    // window [-3,3] x [-2,2]: plot 600 x 400; cell (row 0, col 0) is the top-left corner
    const px = (re: number, im: number) => ({
      clientX: 62 + ((re + 3) / 6) * 600,
      clientY: 10 + ((2 - im) / 4) * 400,
    });
    fireEvent.pointerMove(svg, px(-2.9, 1.9));
    expect(screen.getByTestId("hover-readout")).toHaveTextContent(
      /z = -2\.9 \+ 1\.9i; arg f\(z\) ≈ -1\.00π; \|f\(z\)\| ≈ 0/,
    );
    // row 1 (im in [0, 1]), col 2 (re in [-1, 0]) is the undefined cell
    fireEvent.pointerMove(svg, px(-0.5, 0.5));
    expect(screen.getByTestId("hover-readout")).toHaveTextContent(/undefined here/);
    fireEvent.pointerLeave(svg);
    expect(screen.getByTestId("hover-readout")).toHaveTextContent(/Move over the picture/);
  });

  it("moves a handle by dragging and by the arrow keys, and gives it a name for assistive technology", () => {
    const onMove = vi.fn();
    render(
      <ComplexPlaneFigure
        window={W}
        handles={[{ id: "radius", re: 1, im: 0, label: "Radius" }]}
        onHandleMove={onMove}
      />,
    );
    const h = screen.getByRole("slider", { name: "Radius" });
    expect(h).toHaveAttribute("tabindex", "0");
    fireEvent.pointerDown(h, { ...clientOf(1, 0), pointerId: 1 });
    fireEvent.pointerMove(h, { ...clientOf(2, 1), pointerId: 1 });
    const [id, re, im] = onMove.mock.calls.at(-1)!;
    expect(id).toBe("radius");
    expect(re).toBeCloseTo(2, 1);
    expect(im).toBeCloseTo(1, 1);
    fireEvent.pointerUp(h, { pointerId: 1 });
    onMove.mockClear();
    fireEvent.pointerMove(h, clientOf(0, 0)); // not dragging any more
    expect(onMove).not.toHaveBeenCalled();
    fireEvent.keyDown(h, { key: "ArrowRight" });
    expect(onMove).toHaveBeenLastCalledWith("radius", 1.06, 0);
    fireEvent.keyDown(h, { key: "ArrowUp", shiftKey: true });
    expect(onMove).toHaveBeenLastCalledWith("radius", 1, 0.6);
  });

  it("turns a press-and-drag into a stroke and a tap into a click, and closes on the first vertex", () => {
    const onClick = vi.fn();
    const onStroke = vi.fn();
    const onClose = vi.fn();
    const drawing = {
      active: true,
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
      ] as [number, number][],
      closed: false,
      onClick,
      onStroke,
      onClose,
    };
    render(<ComplexPlaneFigure window={W} drawing={drawing} />);
    const surface = screen.getByTestId("draw-surface");
    fireEvent.pointerDown(surface, { ...clientOf(-2, -2), pointerId: 1 });
    fireEvent.pointerUp(surface, { ...clientOf(-2, -2), pointerId: 1 });
    expect(onClick).toHaveBeenCalledTimes(1);
    expect(onClick.mock.calls[0]![0]).toBeCloseTo(-2, 1);
    fireEvent.pointerDown(surface, { ...clientOf(0, 0), pointerId: 1 });
    fireEvent.pointerUp(surface, { ...clientOf(0.02, 0), pointerId: 1 });
    expect(onClose).toHaveBeenCalledTimes(1);
    fireEvent.pointerDown(surface, { ...clientOf(-1, -1), pointerId: 2 });
    for (const [re, im] of [
      [-0.8, -1],
      [-0.4, -0.9],
      [0, -0.5],
    ] as const) {
      fireEvent.pointerMove(surface, { ...clientOf(re, im), pointerId: 2 });
    }
    fireEvent.pointerUp(surface, { ...clientOf(0, -0.5), pointerId: 2 });
    expect(onStroke).toHaveBeenCalledOnce();
    expect(onStroke.mock.calls[0]![0].length).toBeGreaterThanOrEqual(3);
  });

  it("closes an open path when the first corner's handle is clicked, and only that one", () => {
    const onClose = vi.fn();
    const onMove = vi.fn();
    const points: [number, number][] = [
      [0, 0],
      [1, 0],
      [1, 1],
    ];
    render(
      <ComplexPlaneFigure
        window={W}
        handles={points.map((p, k) => ({
          id: `v${k}`,
          re: p[0],
          im: p[1],
          label: `Vertex ${k + 1}`,
        }))}
        onHandleMove={onMove}
        drawing={{
          active: true,
          points,
          closed: false,
          onClick: vi.fn(),
          onStroke: vi.fn(),
          onClose,
        }}
      />,
    );
    const second = screen.getByRole("slider", { name: "Vertex 2" });
    fireEvent.pointerDown(second, { ...clientOf(1, 0), pointerId: 1 });
    fireEvent.pointerUp(second, { ...clientOf(1, 0), pointerId: 1 });
    expect(onClose).not.toHaveBeenCalled();
    const first = screen.getByRole("slider", { name: "Vertex 1" });
    fireEvent.pointerDown(first, { ...clientOf(0, 0), pointerId: 1 });
    fireEvent.pointerMove(first, {
      clientX: clientOf(0, 0).clientX + 1,
      clientY: clientOf(0, 0).clientY,
      pointerId: 1,
    });
    fireEvent.pointerUp(first, { ...clientOf(0, 0), pointerId: 1 });
    expect(onClose).toHaveBeenCalledOnce();
    expect(onMove).not.toHaveBeenCalled(); // a tremor under 3 px is a click, not a drag
    // a real drag of the first corner moves it and does not close the path
    fireEvent.pointerDown(first, { ...clientOf(0, 0), pointerId: 1 });
    fireEvent.pointerMove(first, { ...clientOf(-1, -1), pointerId: 1 });
    fireEvent.pointerUp(first, { ...clientOf(-1, -1), pointerId: 1 });
    expect(onClose).toHaveBeenCalledOnce();
    expect(onMove).toHaveBeenCalled();
  });

  it("reads a drag against where the plot was when it started, even if the page reflows under it", () => {
    const onMove = vi.fn();
    render(
      <ComplexPlaneFigure
        window={W}
        handles={[{ id: "center", re: 0, im: 1, label: "Centre" }]}
        onHandleMove={onMove}
      />,
    );
    const svg = screen.getByRole("img", { name: "Complex plane picture" });
    let top = 0;
    vi.spyOn(svg, "getBoundingClientRect").mockImplementation(
      () =>
        ({
          left: 0,
          top,
          width: 674,
          height: 650,
          right: 674,
          bottom: top + 650,
          x: 0,
          y: top,
          toJSON: () => ({}),
        }) as DOMRect,
    );
    const h = screen.getByRole("slider", { name: "Centre" });
    fireEvent.pointerDown(h, { ...clientOf(0, 1), pointerId: 1 });
    top = -270; // the text box above it changed and the page scrolled: the plot moved up on screen
    fireEvent.pointerMove(h, { ...clientOf(0.5, 1), pointerId: 1 });
    const [, re, im] = onMove.mock.calls.at(-1)!;
    expect(re).toBeCloseTo(0.5, 1);
    expect(im).toBeCloseTo(1, 1);
    fireEvent.pointerUp(h, { pointerId: 1 });
  });

  it("makes markers selectable by click and by keyboard when asked", () => {
    const onSelect = vi.fn();
    render(
      <ComplexPlaneFigure
        window={W}
        points={PICTURE.points}
        onPointSelect={onSelect}
        selectedPoint={1}
      />,
    );
    const marks = screen.getAllByRole("button");
    fireEvent.click(marks[0]!);
    expect(onSelect).toHaveBeenCalledWith(0);
    fireEvent.keyDown(marks[1]!, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith(1);
    expect(marks[1]).toHaveAttribute("aria-pressed", "true");
  });

  it("says a picture is samples and not a proof", () => {
    render(<ComplexPlaneFigure window={W} grid={GRID} />);
    expect(screen.getByTestId("not-evidence")).toHaveTextContent(/not a proof/);
  });
});
