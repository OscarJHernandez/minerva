import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { LimitCheck, LimitReport } from "@/lib/chat-types";
import { LimitCard } from "./limit-card";

const check: LimitCheck = {
  kind: "finite",
  method: "sequence",
  passed: true,
  verdict: "agrees",
  samples: 288,
  scales: 12,
  parameter_sets: 0,
  precisions: [150, 250],
  rate: "2.00",
  rate_spread: "0.00",
  closest_error: "3.759e-48",
  closest_scale: "1e-24",
  extrapolated: null,
  sizes: [],
};

const base: LimitReport = {
  status: "ok",
  variable: "x",
  point_latex: "0",
  direction: "both",
  input_latex: "\\frac{1 - \\cos{\\left(x \\right)}}{x^{2}}",
  limit_latex: "\\frac{1}{2}",
  limit_text: "1/2",
  kind: "finite",
  existence: "exists",
  source: "sympy_limit",
  method: "sequence",
  sides: [
    {
      side: "right",
      status: "ok",
      kind: "finite",
      limit_latex: "\\frac{1}{2}",
      source: "sympy_limit",
      reason: null,
      check,
    },
    {
      side: "left",
      status: "ok",
      kind: "finite",
      limit_latex: "\\frac{1}{2}",
      source: "sympy_limit",
      reason: null,
      check,
    },
  ],
  claimed_latex: null,
  claim_verdict: null,
  verification: { points_checked: 576, points_agreed: 576, passed: true },
  reason: null,
  notes: [],
  message: "Checked numerically against the original expression (evidence, not a proof).",
  duration_ms: 90,
};

describe("LimitCard", () => {
  it("shows a verified limit as numerical evidence and each side's measured rate", () => {
    render(<LimitCard report={base} />);
    expect(screen.getByTestId("limit-value")).toBeTruthy();
    expect(screen.getByText(/Numerical evidence, not a proof/)).toBeTruthy();
    expect(screen.getByText("Checked numerically")).toBeTruthy();
    expect(screen.getAllByText(/error shrinks like distance\^2\.00/)).toHaveLength(2);
  });

  it("distinguishes a sampled window from an error at one point", () => {
    const sequence_summary = "Worst sampled error 4.329e-46 for sampled distance in [1e-24, 1e-23)";
    const sides = base.sides.map((s) => ({ ...s, check: { ...check, sequence_summary } }));
    render(<LimitCard report={{ ...base, sides }} />);
    expect(screen.getAllByText(/Worst sampled error.*1e-23/)).toHaveLength(2);
    expect(screen.queryByText(/error at the closest scale/)).toBeNull();
  });

  it("says a two-sided limit does not exist and shows no limit value", () => {
    const report: LimitReport = {
      ...base,
      status: "unsupported",
      limit_latex: null,
      limit_text: null,
      kind: null,
      existence: "does_not_exist",
      reason: "one_sided_limits_differ",
      sides: base.sides.map((s, i) => ({ ...s, limit_latex: i === 0 ? "1" : "-1" })),
    };
    render(<LimitCard report={report} />);
    expect(screen.getByTestId("does-not-exist").textContent).toContain("does not exist");
    expect(screen.queryByTestId("limit-value")).toBeNull();
  });

  it("shows nothing as a value when the limit was not verified", () => {
    const report: LimitReport = {
      ...base,
      status: "not_verified",
      limit_latex: null,
      limit_text: null,
      kind: null,
      existence: null,
      reason: "no_candidate",
      sides: [
        {
          side: "right",
          status: "not_verified",
          kind: null,
          limit_latex: null,
          source: null,
          reason: "no_candidate",
          check: null,
        },
      ],
      message: "No single value was found",
    };
    render(<LimitCard report={report} />);
    expect(screen.queryByTestId("limit-value")).toBeNull();
    expect(screen.getAllByText(/may oscillate/).length).toBeGreaterThan(0);
  });

  it("states whether the user's claimed value matches, and never marks it as the limit", () => {
    render(
      <LimitCard
        report={{ ...base, claimed_latex: "\\frac{1}{2} + 10^{-6}", claim_verdict: "differs" }}
      />,
    );
    expect(screen.getByTestId("claim").textContent).toContain("does not match the verified limit");
  });

  it("describes a Riemann sum by its partial sums and extrapolation", () => {
    const sums: LimitReport = {
      ...base,
      method: "partial_sums",
      source: "riemann_integral",
      point_latex: "\\infty",
      variable: "N",
      sides: [
        {
          side: "infinity",
          status: "ok",
          kind: "finite",
          limit_latex: "\\frac{1}{3}",
          source: "riemann_integral",
          reason: null,
          check: {
            ...check,
            method: "partial_sums",
            verdict: "extrapolated",
            precisions: [30, 50],
            sizes: [25, 50, 100, 200, 400, 800, 1600, 3200],
            extrapolated: "0.333333333333",
            closest_error: "4e-51",
            closest_scale: "N=3200",
          },
        },
      ],
      limit_latex: "\\frac{1}{3}",
      notes: ["N was read as a positive integer"],
    };
    render(<LimitCard report={sums} />);
    expect(screen.getByText(/Partial sums at N = 25 to 3200, extrapolated/)).toBeTruthy();
    expect(screen.getByText(/N was read as a positive integer/)).toBeTruthy();
  });
});
