import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE, RESIDUE, THROUGH_POLE } from "./__fixtures__/complex-fixtures";
import { ComplexExplorer, type ExplorerRun } from "./complex-explorer";

const WIN = { re: [-3, 3] as [number, number], im: [-3, 3] as [number, number] };
const clientOf = (re: number, im: number) => ({
  clientX: 62 + ((re + 3) / 6) * 600,
  clientY: 10 + ((3 - im) / 6) * 600,
});

function mount(onRun: (r: ExplorerRun) => Promise<ComplexPlaneResult | null | undefined>) {
  return render(<ComplexExplorer window={WIN} picture={PICTURE} onRun={onRun} />);
}

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

async function chooseCircle() {
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Contour preset" }), "circle");
}

describe("ContourEditor in the explorer", () => {
  it("places a preset as a starting position that is not the user's numbers until they take it", async () => {
    const onRun = vi.fn().mockResolvedValue(INTEGRATE);
    mount(onRun);
    expect(screen.getByRole("button", { name: "Integrate ∮ f dz" })).toBeDisabled();
    await chooseCircle();
    expect(screen.getByTestId("starting-position")).toHaveTextContent(/not your numbers/);
    expect(screen.getByRole("button", { name: "Integrate ∮ f dz" })).toBeDisabled();
    expect(screen.getByTestId("preview-path")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    expect(screen.queryByTestId("starting-position")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Integrate ∮ f dz" })).toBeEnabled();
  });

  it("dragging a handle updates the typed field and counts as the user's number", async () => {
    mount(vi.fn());
    await chooseCircle();
    const radius = screen.getByRole("textbox", { name: "Radius" }) as HTMLInputElement;
    const before = Number(radius.value);
    const h = screen.getByRole("slider", { name: "Radius" });
    fireEvent.pointerDown(h, { ...clientOf(before, 0), pointerId: 1 });
    fireEvent.pointerMove(h, { ...clientOf(2.5, 0), pointerId: 1 });
    fireEvent.pointerUp(h, { pointerId: 1 });
    expect(
      Number((screen.getByRole("textbox", { name: "Radius" }) as HTMLInputElement).value),
    ).toBeCloseTo(2.5, 1);
    expect(screen.queryByTestId("starting-position")).not.toBeInTheDocument();
  });

  it("typing a radius moves the handle, and arrow keys move a focused handle", async () => {
    mount(vi.fn());
    await chooseCircle();
    const radius = screen.getByRole("textbox", { name: "Radius" });
    await userEvent.clear(radius);
    await userEvent.type(radius, "1.5");
    expect(screen.getByRole("slider", { name: "Radius" })).toHaveAttribute(
      "aria-valuetext",
      expect.stringContaining("1.5"),
    );
    fireEvent.keyDown(screen.getByRole("slider", { name: "Radius" }), {
      key: "ArrowRight",
      shiftKey: true,
    });
    expect(
      Number((screen.getByRole("textbox", { name: "Radius" }) as HTMLInputElement).value),
    ).toBeCloseTo(2.1, 5);
  });

  it("shows the browser's winding numbers as a preview", async () => {
    mount(vi.fn());
    await chooseCircle();
    // a circle centred on the window's middle contains neither pole at i and -i only if small; make it round i
    await userEvent.clear(screen.getByLabelText("Centre, imaginary part"));
    await userEvent.type(screen.getByLabelText("Centre, imaginary part"), "1");
    await userEvent.clear(screen.getByRole("textbox", { name: "Radius" }));
    await userEvent.type(screen.getByRole("textbox", { name: "Radius" }), "0.5");
    const badges = screen.getAllByTestId("winding-badge");
    expect(badges.map((b) => b.querySelector("text")?.textContent)).toEqual(["1 ~", "0 ~"]);
    expect(screen.getByTestId("preview-note")).toHaveTextContent(/preview/);
  });

  it("draws by clicking, closes the path, undoes and clears, and sends a polygon", async () => {
    const onRun = vi.fn().mockResolvedValue(INTEGRATE);
    mount(onRun);
    await userEvent.click(screen.getByRole("button", { name: "Draw by hand" }));
    const surface = screen.getByTestId("draw-surface");
    const tap = (re: number, im: number) => {
      fireEvent.pointerDown(surface, { ...clientOf(re, im), pointerId: 1 });
      fireEvent.pointerUp(surface, { ...clientOf(re, im), pointerId: 1 });
    };
    tap(-1, -1);
    tap(1, -1);
    tap(0, 1.5);
    expect(screen.getByTestId("vertex-count")).toHaveTextContent("3 points");
    await userEvent.click(screen.getByRole("button", { name: "Undo last point" }));
    expect(screen.getByTestId("vertex-count")).toHaveTextContent("2 points");
    tap(0, 1.5);
    tap(-1, -1); // back on the first vertex: closes
    expect(screen.getByTestId("draw-controls")).toHaveTextContent(/closed/);
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await waitFor(() => expect(onRun).toHaveBeenCalledOnce());
    const sent = onRun.mock.calls[0]![0];
    expect(sent.action).toBe("integrate");
    expect(sent.contour).toMatchObject({ kind: "polygon", closed: true });
    expect(sent.contour.points).toHaveLength(3);
    await userEvent.click(screen.getByRole("button", { name: "Undo last point" })); // reopens
    expect(screen.getByRole("button", { name: "Close path" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Clear" }));
    expect(screen.getByTestId("vertex-count")).toHaveTextContent("0 points");
  });

  it("sketches freehand and simplifies the stroke to a few vertices", async () => {
    const onRun = vi.fn().mockResolvedValue(INTEGRATE);
    mount(onRun);
    await userEvent.click(screen.getByRole("button", { name: "Draw by hand" }));
    const surface = screen.getByTestId("draw-surface");
    fireEvent.pointerDown(surface, { ...clientOf(-1, -1), pointerId: 1 });
    // a straight run in many tiny moves: a line of 40 points
    for (let k = 1; k <= 40; k++)
      fireEvent.pointerMove(surface, { ...clientOf(-1 + k * 0.05, -1), pointerId: 1 });
    fireEvent.pointerUp(surface, { ...clientOf(1, -1), pointerId: 1 });
    const n = Number(/(\d+) points/.exec(screen.getByTestId("vertex-count").textContent!)![1]);
    expect(n).toBeLessThanOrEqual(3);
    expect(n).toBeGreaterThanOrEqual(2);
  });

  it("reverses the orientation of a preset and of a drawn path", async () => {
    const onRun = vi.fn().mockResolvedValue(INTEGRATE);
    mount(onRun);
    await chooseCircle();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Reverse orientation" }));
    expect(screen.getByLabelText("Direction")).toHaveValue("cw");
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    expect(onRun.mock.calls[0]![0].contour).toMatchObject({ kind: "circle", orientation: "cw" });
  });
});

describe("ComplexExplorer", () => {
  it("replaces the preview with the engine's winding numbers and shows the integral and residues", async () => {
    const onRun = vi.fn().mockResolvedValue(INTEGRATE);
    mount(onRun);
    await chooseCircle();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Check winding numbers" }));
    expect(onRun.mock.calls[0]![0].action).toBe("contour");
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    const q = await screen.findByTestId("quadrature");
    expect(q).toHaveTextContent(/3\.141592/);
    expect(screen.getByTestId("agree")).toHaveTextContent(/agree/);
    expect(screen.getByTestId("agree")).toHaveTextContent(/not a proof/);
    expect(screen.getAllByTestId("residue-term")).toHaveLength(1);
    const badges = screen.getAllByTestId("winding-badge");
    expect(badges.every((b) => b.getAttribute("data-preview") === "false")).toBe(true);
    expect(screen.getByTestId("contour-path")).toBeInTheDocument();
  });

  it("hides an answer once the contour has changed, and says so", async () => {
    mount(vi.fn().mockResolvedValue(INTEGRATE));
    await chooseCircle();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await screen.findByTestId("quadrature");
    const radius = screen.getByRole("textbox", { name: "Radius" });
    await userEvent.clear(radius);
    await userEvent.type(radius, "2");
    expect(screen.queryByTestId("quadrature")).not.toBeInTheDocument();
    expect(screen.getByTestId("stale-note")).toBeInTheDocument();
  });

  it("explains a refusal in plain words", async () => {
    mount(vi.fn().mockResolvedValue(THROUGH_POLE));
    await chooseCircle();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    const refusal = await screen.findByTestId("refusal");
    expect(refusal).toHaveTextContent(/passes through a pole/);
    expect(screen.getByTestId("flags")).toHaveTextContent(
      /passes through a pole \(pole at 0 \+ 1i\)/,
    );
  });

  it("finds a residue at the marked point the user clicked", async () => {
    const onRun = vi.fn().mockResolvedValue(RESIDUE);
    mount(onRun);
    const residueBtn = screen.getByRole("button", { name: "Residue at point" });
    expect(residueBtn).toBeDisabled();
    const marks = screen.getAllByTestId("point-marker");
    fireEvent.click(marks[0]!);
    expect(screen.getByTestId("selected-point")).toHaveTextContent(/pole at 0 \+ 1i/);
    await userEvent.type(screen.getByLabelText(/Laurent terms/), "3");
    await userEvent.click(residueBtn);
    expect(onRun).toHaveBeenCalledWith({ action: "residue", point: [0, 1], laurent_order: 3 });
    const answer = await screen.findByTestId("residue-answer");
    expect(within(answer).getByTestId("residue-result")).toHaveTextContent(/pole of order 1/);
    expect(within(answer).getByTestId("residue-check")).toHaveTextContent(/agrees/);
  });
});

describe("ComplexExplorer: the result", () => {
  async function integrate(answer: ComplexPlaneResult) {
    mount(vi.fn().mockResolvedValue(answer));
    await chooseCircle();
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await screen.findByTestId("agree");
  }

  it("shows the verified value once, labelled, and tells the residue route from a numerical estimate", async () => {
    await integrate(INTEGRATE);
    expect(screen.getAllByTestId("result-latex")).toHaveLength(1);
    expect(screen.getByTestId("result-latex")).toHaveTextContent(/oint f/);
    expect(screen.getByTestId("agree")).toHaveTextContent(/sum of residues/);
  });

  it("keeps the picture's other markers when the integral names only the pole it needed", async () => {
    await integrate({ ...INTEGRATE, points: [PICTURE.points![0]!] });
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
  });

  it("does not claim a residue route for a numerical estimate, and writes round-off as 0", async () => {
    await integrate({
      ...INTEGRATE,
      residue_sum: undefined,
      result_latex: undefined,
      evidence: "numerical_estimate",
      quadrature: { value_re: 0, value_im: -1.57e-31, error_estimate: 1e-20, digits: 15 },
      notes: ["orientation: ccw", "orientation: ccw"],
    });
    const agree = screen.getByTestId("agree");
    expect(agree).toHaveTextContent(/two quadrature rules/i);
    expect(agree).not.toHaveTextContent(/residue sum|sum of residues gave/);
    expect(screen.getByTestId("quadrature")).not.toHaveTextContent(/e-31/);
    expect(screen.getByTestId("result-latex")).not.toHaveTextContent(/10\^|e-31/);
    expect(screen.getAllByText("orientation: ccw")).toHaveLength(1);
  });

  it("groups the actions in a contour row and a point row", () => {
    mount(vi.fn());
    const c = screen.getByTestId("contour-actions");
    expect(within(c).getByRole("button", { name: "Integrate ∮ f dz" })).toBeInTheDocument();
    const p = screen.getByTestId("point-actions");
    expect(within(p).getByLabelText(/Laurent terms/)).toBeInTheDocument();
    expect(within(p).getByRole("button", { name: "Residue at point" })).toBeInTheDocument();
    expect(within(p).getByTestId("selected-point")).toBeInTheDocument();
  });

  it("dims a stale picture and says to redraw it", () => {
    render(<ComplexExplorer window={WIN} picture={PICTURE} onRun={vi.fn()} pictureStale />);
    expect(screen.getByTestId("picture-stale")).toHaveTextContent(/redraw the picture/);
    expect(screen.getByTestId("figure-wrap")).toHaveAttribute("data-stale", "true");
  });
});
