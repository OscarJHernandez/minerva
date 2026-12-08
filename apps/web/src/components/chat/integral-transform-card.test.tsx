import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { IntegralTransformReport } from "@/lib/chat-types";
import { IntegralTransformCard } from "./integral-transform-card";

const base: IntegralTransformReport = {
  status: "ok",
  action: "laplace",
  variable: "t",
  result_variable: "s",
  input_latex: "t",
  result_latex: "\\frac{1}{s^{2}}",
  conditions_latex: ["s > 0"],
  verdict: null,
  disagreements: [],
  verification: {
    method: "quadrature",
    numeric_points: 8,
    points_agreed: 8,
    parameter_sets: 0,
    max_rel_error: "1e-12",
    tolerance: "1e-8",
    symbolic_zero: null,
    passed: true,
    note: "",
  },
  reason: null,
  notes: [],
  message: "",
  duration_ms: 5,
};

describe("IntegralTransformCard", () => {
  it("shows a verified result as numerical evidence", () => {
    render(<IntegralTransformCard report={base} />);
    expect(screen.getByTestId("transform-result")).toBeTruthy();
    expect(screen.getByText(/not a proof/)).toBeTruthy();
    expect(screen.getByTestId("transform-check").textContent).toContain("8 points");
  });

  it("gives only a verdict for a candidate that disagrees", () => {
    render(
      <IntegralTransformCard
        report={{
          ...base,
          result_latex: null,
          verdict: "disagrees",
          disagreements: [{ point: "s = 2", relative_difference: "0.3" }],
        }}
      />,
    );
    expect(screen.getByTestId("candidate-verdict").textContent).toContain(
      "correct result is not shown",
    );
    expect(screen.queryByTestId("transform-result")).toBeNull();
    expect(screen.getByTestId("disagreements").textContent).toContain("s = 2");
  });

  it("explains a missing order from the user", () => {
    render(
      <IntegralTransformCard
        report={{
          ...base,
          status: "unsupported",
          result_latex: null,
          verification: null,
          reason: "order_missing",
        }}
      />,
    );
    expect(screen.getByText(/yours to give/)).toBeTruthy();
  });
});
