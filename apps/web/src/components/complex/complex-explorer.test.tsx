import { render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE, RESIDUE, THROUGH_POLE } from "./__fixtures__/complex-fixtures";
import { ComplexExplorer } from "./complex-explorer";

const WIN = { re: [-3, 3] as [number, number], im: [-3, 3] as [number, number] };
const CIRCLE = { kind: "circle" as const, center: [0, 1] as [number, number], radius: 1 };

function mount(props: Partial<React.ComponentProps<typeof ComplexExplorer>> = {}) {
  return render(<ComplexExplorer window={WIN} picture={PICTURE} {...props} />);
}

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

describe("ComplexExplorer", () => {
  it("has no controls of its own", () => {
    mount({ contour: CIRCLE, answer: INTEGRATE });
    for (const role of ["button", "combobox", "checkbox", "switch", "radio", "textbox"]) {
      expect(screen.queryAllByRole(role)).toEqual([]);
    }
  });

  it("shows the browser's winding numbers as a preview sentence until the engine answers", () => {
    mount({ contour: CIRCLE });
    const badges = screen.getAllByTestId("winding-badge");
    expect(badges.map((b) => b.querySelector("text")?.textContent)).toEqual(["1 ~", "0 ~"]);
    expect(screen.getByTestId("preview-note")).toHaveTextContent(/preview.*0 \+ 1i: 1/);
  });

  it("shows the integral, the two routes and the engine's winding numbers", () => {
    mount({ contour: CIRCLE, answer: INTEGRATE });
    expect(screen.getByTestId("quadrature")).toHaveTextContent(/3\.141592/);
    expect(screen.getByTestId("agree")).toHaveTextContent(/agree/);
    expect(screen.getByTestId("agree")).toHaveTextContent(/not a proof/);
    expect(screen.getAllByTestId("residue-term")).toHaveLength(1);
    expect(screen.queryByTestId("preview-note")).not.toBeInTheDocument();
    const badges = screen.getAllByTestId("winding-badge");
    expect(badges.every((b) => b.getAttribute("data-preview") === "false")).toBe(true);
    expect(screen.getByTestId("contour-path")).toBeInTheDocument();
    expect(screen.getAllByTestId("result-latex")).toHaveLength(1);
  });

  it("explains a refusal in plain words", () => {
    mount({ contour: CIRCLE, answer: THROUGH_POLE });
    expect(screen.getByTestId("refusal")).toHaveTextContent(/passes through a pole/);
    expect(screen.getByTestId("flags")).toHaveTextContent(
      /passes through a pole \(pole at 0 \+ 1i\)/,
    );
  });

  it("writes a residue answer under its own heading", () => {
    mount({ residues: [{ label: "at 0 + 1i", result: RESIDUE }] });
    const answer = screen.getByTestId("residue-answer");
    expect(answer).toHaveTextContent(/Residue at 0 \+ 1i/);
    expect(within(answer).getByTestId("residue-result")).toHaveTextContent(/pole of order 1/);
    expect(within(answer).getByTestId("residue-check")).toHaveTextContent(/agrees/);
  });

  it("keeps the picture's other markers when the integral names only the pole it needed", () => {
    mount({ answer: { ...INTEGRATE, points: [PICTURE.points![0]!] } });
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
  });

  it("does not claim a residue route for a numerical estimate, and writes round-off as 0", () => {
    const estimate: ComplexPlaneResult = {
      ...INTEGRATE,
      residue_sum: undefined,
      result_latex: undefined,
      evidence: "numerical_estimate",
      quadrature: { value_re: 0, value_im: -1.57e-31, error_estimate: 1e-20, digits: 15 },
      notes: ["orientation: ccw", "orientation: ccw"],
    };
    mount({ answer: estimate });
    const agree = screen.getByTestId("agree");
    expect(agree).toHaveTextContent(/two quadrature rules/i);
    expect(agree).not.toHaveTextContent(/residue sum|sum of residues gave/);
    expect(screen.getByTestId("quadrature")).not.toHaveTextContent(/e-31/);
    expect(screen.getByTestId("result-latex")).not.toHaveTextContent(/10\^|e-31/);
    expect(screen.getAllByText("orientation: ccw")).toHaveLength(1);
  });

  it("dims a stale picture", () => {
    mount({ pictureStale: true });
    expect(screen.getByTestId("figure-wrap")).toHaveAttribute("data-stale", "true");
  });
});
