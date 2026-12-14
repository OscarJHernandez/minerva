import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE, RESIDUE } from "../complex/__fixtures__/complex-fixtures";
import { ApiError } from "@/lib/api";
import { ASK_DELAY_MS, ComplexWorkbench, READ_DELAY_MS } from "./complex-workbench";

const complexPlane = vi.fn<(r: ComplexPlaneArgs) => Promise<ComplexPlaneResult>>();
vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api")>("@/lib/api");
  return { ...actual, api: { complexPlane: (r: ComplexPlaneArgs) => complexPlane(r) } };
});

const clientOf = (re: number, im: number) => ({
  clientX: 62 + ((re + 3) / 6) * 600,
  clientY: 10 + ((3 - im) / 6) * 600,
});

beforeEach(() => {
  complexPlane.mockReset();
  complexPlane.mockImplementation(async (r) =>
    r.action === "integrate" ? INTEGRATE : r.action === "residue" ? RESIDUE : PICTURE,
  );
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});
afterEach(() => vi.useRealTimers());

const box = () => screen.getByLabelText("Complex plane statements") as HTMLTextAreaElement;
const type = (text: string) => fireEvent.change(box(), { target: { value: text } });
const runNow = () => fireEvent.keyDown(box(), { key: "Enter", ctrlKey: true });
const BASE = "f = 1/(z^2+1)\nwindow -3..3, -3..3";

describe("ComplexWorkbench", () => {
  it("is one text box and the picture: no button, select, checkbox, switch or radio", async () => {
    render(<ComplexWorkbench />);
    const check = () => {
      for (const role of ["button", "combobox", "checkbox", "switch", "radio"]) {
        expect(screen.queryAllByRole(role), role).toEqual([]);
      }
      expect(document.querySelectorAll("button, select, input")).toHaveLength(0);
    };
    check();
    type(`${BASE}\ncontour |z - i| = 1\nintegrate\nresidue at i terms 3`);
    runNow();
    await screen.findByTestId("quadrature");
    await screen.findByTestId("residue-answer");
    check();
    expect(screen.getAllByRole("textbox")).toHaveLength(1);
  });

  it("writes one `value at` line when the picture is clicked, and shows the value in words", async () => {
    complexPlane.mockImplementation(async (r) =>
      r.action === "value"
        ? {
            status: "ok",
            action: "value",
            value_re: 0.5,
            value_im: 0.25,
            value_latex: "0.5 + 0.25 i",
            value_modulus: 0.559,
            value_argument: 0.4636,
            value_digits: [30, 60],
            check: { agree: true, error: 1e-40 },
          }
        : PICTURE,
    );
    render(<ComplexWorkbench />);
    type(BASE);
    runNow();
    await screen.findByTestId("complex-figure");
    const surface = screen.getByTestId("pick-surface");
    fireEvent.click(surface, clientOf(1.5, -2));
    expect(box().value).toContain("value at 1.5-2i");
    fireEvent.click(surface, clientOf(-1, 1));
    expect(box().value.match(/value at/g)).toHaveLength(1);
    expect(box().value).toContain("value at -1+i");
    await waitFor(
      () => expect(screen.getByTestId("value-line")).toHaveTextContent(/evaluated numerically/),
      { timeout: 4000 },
    );
    const line = screen.getByTestId("value-line");
    expect(line).toHaveTextContent(/30 and 60 digits agree/);
    expect(screen.getByTestId("picked-marker")).toBeInTheDocument();
    expect(complexPlane).toHaveBeenCalledWith(
      expect.objectContaining({ action: "value", point: ["-1", "1"] }),
    );
    for (const role of ["button", "combobox", "checkbox", "switch", "radio"]) {
      expect(screen.queryAllByRole(role), role).toEqual([]);
    }
  });

  it("a click on a pole marker asks for its residue at the marked point, not the value beside it", async () => {
    render(<ComplexWorkbench />);
    type(BASE);
    runNow();
    await screen.findByTestId("complex-figure");
    const surface = screen.getByTestId("pick-surface");
    // a couple of pixels off the pole at i
    fireEvent.click(surface, clientOf(0.02, 1.01));
    expect(box().value).toContain("residue at i");
    expect(box().value).not.toMatch(/value at/);
    // far from every marker: the value under the pointer, as before
    fireEvent.click(surface, clientOf(1.5, -2));
    expect(box().value).toContain("value at 1.5-2i");
    expect(box().value).toContain("residue at i");
  });

  it("asks for the function and the window in words and does not choose them", () => {
    render(<ComplexWorkbench />);
    expect(screen.getByTestId("empty-state")).toHaveTextContent(/does not pick one/);
    type("f = 1/z");
    runNow();
    expect(screen.getByTestId("complex-problems")).toHaveTextContent(/you choose the region/);
    expect(complexPlane).not.toHaveBeenCalled();
  });

  it("posts the picture request the text describes, and draws the picture", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\na = 2\nresolution 96`);
    runNow();
    await waitFor(() => expect(complexPlane).toHaveBeenCalledOnce());
    expect(complexPlane.mock.calls[0]![0]).toEqual({
      action: "picture",
      expression: "1/(z^2+1)",
      variable: "z",
      format: "text",
      parameters: { a: "2" },
      window: { re: [-3, 3], im: [-3, 3] },
      resolution: 96,
    });
    expect(await screen.findByTestId("complex-figure")).toBeInTheDocument();
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
  });

  it("reads after a pause and asks the engine after another, and not twice for the same text", async () => {
    vi.useFakeTimers();
    render(<ComplexWorkbench />);
    type(BASE);
    expect(screen.getByTestId("empty-state")).toBeInTheDocument();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(READ_DELAY_MS + 5);
    });
    expect(complexPlane).not.toHaveBeenCalled();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ASK_DELAY_MS + 5);
    });
    expect(complexPlane).toHaveBeenCalledOnce();
    runNow();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10);
    });
    expect(complexPlane).toHaveBeenCalledOnce();
  });

  it("sends an integral with the contour's numbers and shows the answer as sentences", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\ncontour |z - i| = 1\nintegrate`);
    runNow();
    await screen.findByTestId("quadrature");
    const sent = complexPlane.mock.calls.map((c) => c[0]).find((a) => a.action === "integrate")!;
    expect(sent).toMatchObject({
      expression: "1/(z^2+1)",
      contour: { kind: "circle", center: [0, 1], radius: 1 },
    });
    expect(sent.window).toBeUndefined();
    expect(screen.getByTestId("agree")).toHaveTextContent(/not a proof/);
  });

  it("names a missing radius and sends nothing about the contour", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\ncontour circle\nintegrate`);
    runNow();
    expect(screen.getByTestId("complex-problems")).toHaveTextContent(
      "Line 3: contour circle needs a radius: write |z - c| = r",
    );
    await waitFor(() => expect(complexPlane).toHaveBeenCalledOnce());
    expect(complexPlane.mock.calls[0]![0].action).toBe("picture");
  });

  it("shows a refusal with its reason and no picture", async () => {
    complexPlane.mockResolvedValue({
      status: "parse_error",
      action: "picture",
      reason: "window_missing",
    });
    render(<ComplexWorkbench />);
    type(BASE);
    runNow();
    expect(await screen.findByTestId("refusal")).toHaveTextContent(/needs the region/);
    expect(screen.queryByTestId("complex-figure")).not.toBeInTheDocument();
  });

  it("shows a failed request in words and asks again on Ctrl+Enter", async () => {
    complexPlane.mockRejectedValueOnce(new ApiError(502, "The engine is busy."));
    render(<ComplexWorkbench />);
    type(BASE);
    runNow();
    expect(await screen.findByRole("alert")).toHaveTextContent("The engine is busy.");
    runNow();
    expect(await screen.findByTestId("complex-figure")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("rewrites the contour line when a handle is dragged", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\ncontour |z - i| = 1\nintegrate`);
    runNow();
    await screen.findByTestId("complex-figure");
    const h = screen.getByRole("slider", { name: "Radius" });
    fireEvent.pointerDown(h, { ...clientOf(1, 1), pointerId: 1 });
    fireEvent.pointerMove(h, { ...clientOf(2, 1), pointerId: 1 });
    fireEvent.pointerUp(h, { pointerId: 1 });
    const lines = box().value.split("\n");
    expect(lines[0]).toBe("f = 1/(z^2+1)");
    expect(lines[3]).toBe("integrate");
    const m = /^contour \|z - i\| = ([\d.]+)$/.exec(lines[2]!);
    expect(m).not.toBeNull();
    expect(Number(m![1])).toBeCloseTo(1.99, 1);
  });

  it("rewrites the centre when the centre handle is dragged", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\ncontour |z| = 1`);
    runNow();
    await screen.findByTestId("complex-figure");
    const h = screen.getByRole("slider", { name: "Centre" });
    fireEvent.pointerDown(h, { ...clientOf(0, 0), pointerId: 1 });
    fireEvent.pointerMove(h, { ...clientOf(1, 1), pointerId: 1 });
    fireEvent.pointerUp(h, { pointerId: 1 });
    expect(box().value.split("\n")[2]).toMatch(
      /^contour \|z - \(1\.0\d*\+1\.0\d*i\)\| = 1$|^contour \|z - \(1\+i\)\| = 1$/,
    );
  });

  it("draws a polygon by clicking: each click appends a corner to the polygon line, the first corner closes it", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\npolygon`);
    runNow();
    await screen.findByTestId("complex-figure");
    const surface = screen.getByTestId("draw-surface");
    const tap = (re: number, im: number) => {
      fireEvent.pointerDown(surface, { ...clientOf(re, im), pointerId: 1 });
      fireEvent.pointerUp(surface, { ...clientOf(re, im), pointerId: 1 });
    };
    tap(-1, -1);
    tap(1, -1);
    tap(0, 1.5);
    const poly = box().value.split("\n")[2]!;
    expect(poly).toMatch(/^polygon -1\.0\d*-1\.0\d*i, 1\.0\d*-1\.0\d*i, 1\.\d+i$|^polygon /);
    expect(parseCorners(poly)).toBe(3);
    tap(-1, -1); // back on the first corner
    expect(box().value.split("\n")[2]).toMatch(/ closed$/);
    expect(screen.queryByTestId("draw-surface")).not.toBeInTheDocument();
  });

  it("closes the polygon when the first corner's handle is clicked (the handle sits over the drawing surface)", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\npolygon -1-1i, 1-1i, 0+1.5i`);
    runNow();
    await screen.findByTestId("complex-figure");
    const first = screen.getByRole("slider", { name: "Vertex 1" });
    fireEvent.pointerDown(first, { ...clientOf(-1, -1), pointerId: 1 });
    fireEvent.pointerUp(first, { ...clientOf(-1, -1), pointerId: 1 });
    expect(box().value.split("\n")[2]).toMatch(/ closed$/);
  });

  it("puts the lines about the text under the picture once there is one, so they do not move it", async () => {
    render(<ComplexWorkbench />);
    type(`${BASE}\npolygon -1-1i`);
    runNow();
    const figure = await screen.findByTestId("complex-figure");
    const problems = screen.getByTestId("complex-problems");
    expect(problems).toHaveTextContent("The polygon has 1 corner");
    expect(
      figure.compareDocumentPosition(problems) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("marks the picture stale while the text changes and a new one is drawn", async () => {
    render(<ComplexWorkbench />);
    type(BASE);
    runNow();
    await screen.findByTestId("complex-figure");
    expect(screen.getByTestId("figure-wrap")).toHaveAttribute("data-stale", "false");
    type("f = 1/(z^2+4)\nwindow -3..3, -3..3");
    fireEvent.keyDown(box(), { key: "Enter", metaKey: true });
    await waitFor(() => expect(complexPlane).toHaveBeenCalledTimes(2));
    await waitFor(() =>
      expect(screen.getByTestId("figure-wrap")).toHaveAttribute("data-stale", "false"),
    );
  });
});

function parseCorners(line: string): number {
  return line
    .replace(/^polygon\s*/, "")
    .replace(/\s*closed$/, "")
    .split(",").length;
}
