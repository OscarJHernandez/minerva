import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { EquationStepReport } from "@/lib/chat-types";
import { EquationStepCard } from "./equation-step-card";

const base: EquationStepReport = {
  status: "ok",
  verdict: "forward_only",
  reason: "squared_both_sides",
  offending_latex: null,
  operation_text: "squared both sides",
  route: "radical_squaring",
  before_latex: "\\sqrt{x + 2} = x",
  after_latex: "x + 2 = x^{2}",
  domain: { variable: "x", kind: "real", interval_latex: null, source: "stated" },
  parameters: [],
  multiplicity: false,
  parameter_cases: [],
  solution_lost: null,
  solution_introduced: true,
  witness: null,
  notes: [],
  incomplete: false,
  message: "message text",
};

describe("EquationStepCard", () => {
  it("names the verdict, the domain and the reason, and withholds the value", () => {
    render(<EquationStepCard report={base} />);
    expect(screen.getByText("Extra solutions can appear")).toBeInTheDocument();
    expect(screen.getByTestId("equation-step-domain")).toHaveTextContent(/real numbers/);
    expect(screen.getByTestId("equation-step-reason")).toHaveTextContent(/Squaring both sides/);
    expect(screen.queryByTestId("equation-step-witness")).not.toBeInTheDocument();
    expect(screen.getByTestId("equation-step-withheld")).toHaveTextContent(
      /does not solve the first/,
    );
    expect(document.body.textContent).not.toMatch(/-1/);
  });

  it("shows the value only when the report carries it", () => {
    render(<EquationStepCard report={{ ...base, witness: { lost: null, introduced: "-1" } }} />);
    expect(screen.getByTestId("equation-step-witness")).toBeInTheDocument();
    expect(screen.queryByTestId("equation-step-withheld")).not.toBeInTheDocument();
  });

  it("lists the cases of a conditional verdict and flags an incomplete check", () => {
    render(
      <EquationStepCard
        report={{
          ...base,
          verdict: "conditional",
          reason: "parameter_degenerate",
          parameter_cases: [
            { condition_latex: "a = 0", verdict: "backward_only" },
            { condition_latex: "a \\in (0, \\infty)", verdict: "equivalent" },
          ],
          incomplete: true,
        }}
      />,
    );
    expect(screen.getByTestId("equation-step-cases")).toHaveTextContent(/A solution was lost/);
    expect(screen.getByTestId("equation-step-incomplete")).toBeInTheDocument();
  });
});
