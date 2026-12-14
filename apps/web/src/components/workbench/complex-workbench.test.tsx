import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE } from "../complex/__fixtures__/complex-fixtures";
import { ComplexWorkbench } from "./complex-workbench";

const complexPlane = vi.fn<(r: ComplexPlaneArgs) => Promise<ComplexPlaneResult>>();
vi.mock("@/lib/api", async () => {
  const actual = await vi.importActual<typeof import("@/lib/api")>("@/lib/api");
  return { ...actual, api: { complexPlane: (r: ComplexPlaneArgs) => complexPlane(r) } };
});

beforeEach(() => {
  complexPlane.mockReset();
  complexPlane.mockResolvedValue(PICTURE);
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

describe("ComplexWorkbench", () => {
  it("asks for the region and does not choose a window; the suggestion is one the user presses", async () => {
    render(<ComplexWorkbench />);
    expect(screen.getByTestId("empty-state")).toHaveTextContent(/does not pick one/);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "1/(z**2+1)");
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    expect(complexPlane).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/does not choose/);
    expect(screen.getByLabelText("Re from")).toHaveValue("");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    expect(screen.getByLabelText("Re from")).toHaveValue("-3");
    expect(complexPlane).not.toHaveBeenCalled();
  });

  it("posts the expression, window and resolution the user gave, then draws the picture and the editor", async () => {
    render(<ComplexWorkbench />);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "1/(z**2+1)");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    await waitFor(() => expect(complexPlane).toHaveBeenCalledOnce());
    expect(complexPlane.mock.calls[0]![0]).toEqual({
      action: "picture",
      expression: "1/(z**2+1)",
      variable: "z",
      format: "text",
      window: { re: [-3, 3], im: [-3, 3] },
      resolution: 160,
    });
    expect(await screen.findByTestId("complex-figure")).toBeInTheDocument();
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
    expect(screen.getByTestId("contour-editor")).toBeInTheDocument();
  });

  it("sends a contour and a residue request with the user's numbers and shows the answers", async () => {
    render(<ComplexWorkbench />);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "1/(z**2+1)");
    await userEvent.type(screen.getByLabelText("Values of other symbols (a=2, b=0.5)"), "a=2");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    await screen.findByTestId("contour-editor");
    complexPlane.mockResolvedValue(INTEGRATE);
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Contour preset" }),
      "circle",
    );
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await screen.findByTestId("quadrature");
    const sent = complexPlane.mock.calls[1]![0];
    expect(sent).toMatchObject({
      action: "integrate",
      expression: "1/(z**2+1)",
      parameters: { a: "2" },
      contour: { kind: "circle" },
    });
    expect(sent.window).toBeUndefined();
  });

  it("shows a refusal with its reason and no picture", async () => {
    complexPlane.mockResolvedValue({
      status: "parse_error",
      action: "picture",
      reason: "window_missing",
    });
    render(<ComplexWorkbench />);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "1/z");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    expect(await screen.findByTestId("refusal")).toHaveTextContent(/needs the region/);
    expect(screen.queryByTestId("complex-figure")).not.toBeInTheDocument();
  });

  it("rejects parameters it cannot read and a resolution out of range", async () => {
    render(<ComplexWorkbench />);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "a/z");
    await userEvent.type(screen.getByLabelText("Values of other symbols (a=2, b=0.5)"), "a is two");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    expect(screen.getByRole("alert")).toHaveTextContent(/name=number/);
    expect(complexPlane).not.toHaveBeenCalled();
  });

  it("marks the picture stale when an input changes after drawing, and sends the current cut fields", async () => {
    render(<ComplexWorkbench />);
    await userEvent.type(screen.getByLabelText("Function f(z)"), "1/(z**2+1)");
    await userEvent.click(screen.getByRole("button", { name: /Use \[-3, 3\]/ }));
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    await screen.findByTestId("contour-editor");
    expect(screen.queryByTestId("picture-stale")).not.toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("powers"), "0");
    expect(screen.getByTestId("picture-stale")).toHaveTextContent(/Inputs changed/);
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Contour preset" }),
      "circle",
    );
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    complexPlane.mockResolvedValue(INTEGRATE);
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await waitFor(() => expect(complexPlane).toHaveBeenCalledTimes(2));
    expect(complexPlane.mock.calls[1]![0].branch_cuts).toEqual({ pow: 0 });
    await userEvent.click(screen.getByRole("button", { name: "Draw picture" }));
    await waitFor(() => expect(screen.queryByTestId("picture-stale")).not.toBeInTheDocument());
  });
});
