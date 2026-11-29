import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { Card } from "@/lib/chat-types";
import type { PlotReason, PlotResult, PlotToolArgs } from "@/lib/plot-types";
import {
  holeResult,
  normalResult,
  poissonResult,
  poleResult,
  sinResult,
  windowMissing,
} from "@/test/plot-fixtures";
import { CardView } from "./card-view";
import { MotionRunnerProvider } from "./motion-runner";
import { PLOT_REASON_TEXT, PlotCard } from "./plot-card";

const request: PlotToolArgs = {
  curves: [{ expression: "sin(x)", variable: "x" }],
  window: { lower: "0", upper: "6" },
};

function mount(
  result: PlotResult,
  plot = vi.fn<(r: PlotToolArgs) => Promise<void>>().mockResolvedValue(),
) {
  render(
    <MotionRunnerProvider value={{ run: vi.fn(), plot }}>
      <PlotCard result={result} request={request} />
    </MotionRunnerProvider>,
  );
  return plot;
}

describe("PlotCard", () => {
  it("draws a function as one path and says a plot is samples, not a proof", () => {
    render(<PlotCard result={sinResult} />);
    expect(document.body.textContent).toContain("Drawn from samples");
    const figure = screen.getByTestId("plot-figure");
    expect(figure.querySelectorAll("svg path")).toHaveLength(1);
    expect(screen.getByTestId("not-a-proof")).toHaveTextContent(/shows samples; it is not a proof/);
    expect(document.body.textContent).not.toMatch(/verified|proved/i);
    expect(screen.queryByTestId("excluded")).not.toBeInTheDocument();
    expect(screen.queryByTestId("chosen-window")).not.toBeInTheDocument();
  });

  it("draws the two sides of a pole as separate paths, marks the pole and lists it with its reason", () => {
    render(<PlotCard result={poleResult} />);
    const figure = screen.getByTestId("plot-figure");
    const paths = figure.querySelectorAll("svg path");
    expect(paths).toHaveLength(2);
    for (const p of Array.from(paths)) expect(p.getAttribute("d")?.match(/M/g)).toHaveLength(1);
    expect(screen.getByTestId("pole-mark")).toBeInTheDocument();
    expect(screen.getByTestId("excluded")).toHaveTextContent(/x = 0: a pole/);
  });

  it("marks a point where the curve is undefined with an open circle and says refinement stopped", () => {
    render(<PlotCard result={holeResult} />);
    expect(screen.getByTestId("gap-mark")).toBeInTheDocument();
    expect(screen.queryByTestId("pole-mark")).not.toBeInTheDocument();
    expect(screen.getByTestId("excluded")).toHaveTextContent(/undefined here/);
    expect(screen.getByTestId("unfinished")).toHaveTextContent(/Refinement stopped at its limits/);
  });

  it("says when Minerva chose the window and how much probability lies outside it", () => {
    render(<PlotCard result={normalResult} />);
    expect(screen.getByTestId("chosen-window")).toHaveTextContent(
      /Window chosen by Minerva; probability outside: 0\.000001/,
    );
  });

  it("draws a mass function as bars", () => {
    render(<PlotCard result={poissonResult} />);
    expect(screen.getAllByTestId("mass-bar")).toHaveLength(4);
    expect(screen.getByTestId("plot-figure").querySelectorAll("svg path")).toHaveLength(0);
  });

  it("lists the samples in an accessible table, at most 200 rows per curve", () => {
    const many: PlotResult = {
      ...sinResult,
      curves: [
        {
          ...sinResult.curves[0]!,
          segments: [
            Array.from({ length: 300 }, (_, i): [number, number] => [i / 50, Math.sin(i / 50)]),
          ],
          points: 300,
        },
      ],
    };
    render(<PlotCard result={many} />);
    const details = screen.getByTestId("plot-data");
    expect(details.tagName).toBe("DETAILS");
    expect(within(details).getAllByRole("row", { hidden: true })).toHaveLength(201); // header + 200
    expect(details).toHaveTextContent(/300 points, first 200 shown/);
  });

  it("offers the data as CSV and the drawing as SVG", () => {
    // jsdom has no object URLs: capture what would be saved
    class FakeBlob {
      constructor(readonly parts: string[]) {}
    }
    const created: FakeBlob[] = [];
    vi.stubGlobal("Blob", FakeBlob);
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      writable: true,
      value: (b: FakeBlob) => (created.push(b), "blob:test"),
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      writable: true,
      value: vi.fn(),
    });
    render(<PlotCard result={sinResult} />);
    fireEvent.click(screen.getByRole("button", { name: "Download CSV" }));
    expect(created).toHaveLength(1);
    expect(created[0]!.parts[0]).toMatch(/^curve,kind,x,y\nsin\(x\),function,0,0\n/);
    fireEvent.click(screen.getByRole("button", { name: "Download SVG" }));
    expect(created).toHaveLength(2);
    expect(created[1]!.parts[0]).toContain("<svg");
    expect(created[1]!.parts[0]).not.toContain("var(--");
    vi.unstubAllGlobals();
    Reflect.deleteProperty(URL, "createObjectURL");
    Reflect.deleteProperty(URL, "revokeObjectURL");
  });

  it("a refusal gives its reason and no picture", () => {
    render(<PlotCard result={windowMissing} />);
    const refusal = screen.getByTestId("refusal");
    expect(refusal).toHaveTextContent(/needs the interval/);
    expect(refusal).toHaveTextContent(/No picture is shown/);
    expect(screen.queryByTestId("plot-figure")).not.toBeInTheDocument();
  });

  it("has a sentence for every reason the engine can give", () => {
    const reasons: PlotReason[] = [
      "window_missing",
      "window_invalid",
      "not_numeric",
      "parse_error",
      "unsupported_family",
      "parameter_invalid",
      "parameter_missing",
      "too_many_curves",
      "nothing_to_plot",
      "resource_limit",
    ];
    for (const reason of reasons) expect(PLOT_REASON_TEXT[reason].length).toBeGreaterThan(20);
  });

  it("labels a window or number the user never wrote as the assistant's", () => {
    render(
      <PlotCard
        result={sinResult}
        provenance={{
          who: "assistant",
          values: ["0", "6"],
          label: "window or numbers assumed by the assistant",
        }}
      />,
    );
    const note = screen.getByTestId("assumed-note");
    expect(note).toHaveTextContent(/assumed by the assistant/);
    expect(note).toHaveTextContent(/Not written by you: 0, 6/);
  });

  it("lists the premises a curve holds given", () => {
    const conditional: PlotResult = {
      ...sinResult,
      curves: [{ ...sinResult.curves[0]!, premises: ["a > 0 (not established)"] }],
    };
    render(<PlotCard result={conditional} />);
    expect(screen.getByTestId("premises")).toHaveTextContent(/Holds only given/);
    expect(screen.getByTestId("premises")).toHaveTextContent(/a > 0/);
  });

  it("redraws on the window the user types, through the direct route", async () => {
    const plot = mount(sinResult);
    const form = within(screen.getByRole("form", { name: "Window" }));
    // empty, with the current window as a placeholder: an untouched redraw sends nothing as the user's
    expect(form.getByLabelText(/Lower end/)).toHaveValue("");
    expect(form.getByLabelText(/Lower end/)).toHaveAttribute("placeholder", "0");
    await userEvent.clear(form.getByLabelText(/Lower end/));
    await userEvent.type(form.getByLabelText(/Lower end/), "-2");
    await userEvent.clear(form.getByLabelText(/Upper end/));
    await userEvent.type(form.getByLabelText(/Upper end/), "9");
    await userEvent.click(form.getByRole("button", { name: /Redraw/ }));
    expect(plot).toHaveBeenCalledOnce();
    expect(plot.mock.calls[0]![0]).toEqual({ ...request, window: { lower: "-2", upper: "9" } });
  });

  it("does not resend the shown window as the user's when nothing was typed", async () => {
    const plot = mount(sinResult);
    const form = within(screen.getByRole("form", { name: "Window" }));
    await userEvent.click(form.getByRole("button", { name: /Redraw/ }));
    expect(plot).not.toHaveBeenCalled();
  });

  it("refuses an empty window end without calling the server", async () => {
    const plot = mount(windowMissing);
    const form = within(screen.getByRole("form", { name: "Window" }));
    await userEvent.click(form.getByRole("button", { name: /Redraw/ }));
    expect(plot).not.toHaveBeenCalled();
    expect(form.getByRole("alert")).toHaveTextContent(/both ends/);
  });

  it("has no window form where cards are shown outside a conversation", () => {
    render(<PlotCard result={sinResult} request={request} />);
    expect(screen.queryByRole("form", { name: "Window" })).not.toBeInTheDocument();
  });

  it("is what the card dispatcher draws for a plot card", () => {
    const card = {
      id: "p1",
      tool: "plot",
      type: "plot",
      title: "Plot",
      data: { result: sinResult, request },
    } as Card;
    render(<CardView card={card} />);
    expect(screen.getByTestId("plot-figure")).toBeInTheDocument();
  });
});
