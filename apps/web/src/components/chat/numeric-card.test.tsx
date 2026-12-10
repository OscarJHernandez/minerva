import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Card } from "@/lib/chat-types";
import type { NumericResult } from "@/lib/numeric-types";
import { CardView } from "./card-view";
import { NumericCard } from "./numeric-card";

const metrics: NumericResult = {
  status: "ok",
  action: "classification",
  reason: null,
  message: "a numerical fact about the given numbers, computed exactly; not an identity",
  input_latex: null,
  values_read: {},
  values: [
    {
      key: "precision",
      label: "precision = TP / (TP + FP)",
      exact_latex: "\\frac{4}{5}",
      exact_text: "4/5",
      decimal: "0.8",
      rational: true,
      undefined: null,
    },
    {
      key: "accuracy",
      label: "accuracy = (TP + TN) / (TP + FP + FN + TN)",
      exact_latex: null,
      exact_text: null,
      decimal: null,
      rational: null,
      undefined: "not computed: the number of true negatives was not given",
    },
  ],
  assignments: [],
  digits: 15,
  notes: [],
  check: {
    route: "mpmath at 80 digits",
    compared: 4,
    agreed: 4,
    max_relative_difference: 0,
    passed: true,
  },
};

describe("NumericCard", () => {
  it("attaches a lab direction only to its matching endpoint", () => {
    const values = Object.entries({
      longitudinal_min: "0",
      longitudinal_max: "4",
      transverse_min: "0",
    }).map(([key, value]) => ({
      key,
      label: key,
      exact_latex: value,
      exact_text: value,
      decimal: value,
      rational: true,
      undefined: null,
    }));
    render(
      <NumericCard
        result={{
          ...metrics,
          action: "two_body_decay",
          values,
          directions: { longitudinal_min: "zero", longitudinal_max: "forward" },
        }}
      />,
    );
    expect(screen.getByText("Zero longitudinal momentum").closest("tr")).toHaveTextContent(
      "longitudinal_min",
    );
    expect(screen.getByText("forward in the lab").closest("tr")).toHaveTextContent(
      "longitudinal_max",
    );
    expect(screen.getByText("transverse_min").closest("tr")).not.toHaveTextContent(
      /in the lab|Zero longitudinal/,
    );
  });

  it("shows exact values with decimals and says why a value is not defined", () => {
    render(<NumericCard result={metrics} />);
    expect(screen.getByText("Computed exactly")).toBeTruthy();
    expect(screen.getByText(/0\.8/)).toBeTruthy();
    expect(screen.getByText(/true negatives was not given/)).toBeTruthy();
    expect(screen.getByText(/not an identity/)).toBeTruthy();
  });

  it("shows a refusal and no value", () => {
    render(
      <NumericCard
        result={{
          ...metrics,
          status: "unsupported",
          action: "evaluate",
          reason: "undefined_at_values",
          values: [],
          check: null,
        }}
      />,
    );
    expect(screen.getByTestId("refusal").textContent).toMatch(/division by zero/);
    expect(screen.queryByTestId("values")).toBeNull();
  });

  it("lists numbers the user never wrote and is drawn by CardView", () => {
    const card: Card = {
      id: "n1",
      tool: "evaluate_numeric",
      type: "numeric",
      title: "Exact numbers",
      data: {
        result: metrics,
        request: {},
        provenance: { not_from_user: ["40"], label: "numbers not found in the user's messages" },
      },
    };
    render(<CardView card={card} />);
    expect(screen.getByTestId("not-from-user").textContent).toContain("40");
  });
});
