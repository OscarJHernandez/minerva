import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { PlotToolArgs } from "@/lib/plot-types";
import { sinResult, windowMissing } from "@/test/plot-fixtures";
import { PlotWorkbench } from "./plot-workbench";

const plot = vi.fn<(r: PlotToolArgs) => Promise<typeof sinResult>>();
vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api")>("@/lib/api");
  return { ...actual, api: { plot: (r: PlotToolArgs) => plot(r) } };
});

beforeEach(() => {
  plot.mockReset();
  plot.mockResolvedValue(sinResult);
});

describe("PlotWorkbench", () => {
  it("does not choose a window: both ends are asked for", async () => {
    render(<PlotWorkbench />);
    await userEvent.type(screen.getByLabelText("Expression"), "sin(x)");
    await userEvent.click(screen.getByRole("button", { name: "Plot" }));
    expect(plot).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/does not choose/);
  });

  it("posts the expression, the variable and the window the user typed, and draws the samples", async () => {
    render(<PlotWorkbench />);
    await userEvent.type(screen.getByLabelText("Expression"), "sin(x)");
    await userEvent.type(screen.getByLabelText("Window: lower end"), "0");
    await userEvent.type(screen.getByLabelText("Window: upper end"), "6");
    await userEvent.click(screen.getByRole("button", { name: "Plot" }));
    await waitFor(() => expect(plot).toHaveBeenCalledOnce());
    expect(plot.mock.calls[0]![0]).toEqual({
      curves: [{ expression: "sin(x)", variable: "x", format: "text" }],
      window: { lower: "0", upper: "6" },
    });
    expect(await screen.findByTestId("plot-figure")).toBeInTheDocument();
    expect(screen.getByTestId("not-a-proof")).toHaveTextContent(/not a proof/);
  });

  it("shows a refusal with its reason and no picture", async () => {
    plot.mockResolvedValue(windowMissing as unknown as typeof sinResult);
    render(<PlotWorkbench />);
    await userEvent.type(screen.getByLabelText("Expression"), "sin(x)");
    await userEvent.type(screen.getByLabelText("Window: lower end"), "0");
    await userEvent.type(screen.getByLabelText("Window: upper end"), "6");
    await userEvent.click(screen.getByRole("button", { name: "Plot" }));
    expect(await screen.findByTestId("refusal")).toHaveTextContent(/needs the interval/);
    expect(screen.queryByTestId("plot-figure")).not.toBeInTheDocument();
  });
});
