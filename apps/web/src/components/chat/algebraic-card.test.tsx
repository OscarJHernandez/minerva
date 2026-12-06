import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { AlgebraicCheck, AlgebraicReport } from "@/lib/chat-types";
import { AlgebraicCard } from "./algebraic-card";

const check: AlgebraicCheck = {
  vanishes_at_60: true,
  vanishes_at_120: true,
  residual_60: "1e-60",
  residual_120: "1e-120",
  irreducible: true,
  primitive: true,
  second_algorithm: "agrees",
  symbolic_zero: null,
  passed: true,
};

const base: AlgebraicReport = {
  status: "ok",
  action: "minimal_polynomial",
  variable: "x",
  inputs_latex: ["\\cos{\\left(\\frac{\\pi}{5} \\right)}"],
  polynomial_latex: "4 x^{2} - 2 x - 1 = 0",
  monic_latex: "x^{2} - \\frac{x}{2} - \\frac{1}{4} = 0",
  degree: 2,
  coefficients: ["4", "-2", "-1"],
  check,
  product_latex: null,
  product_coefficients: [],
  all_rational: null,
  all_integer: null,
  distinct: null,
  notes: [],
  features: [],
  message: "The minimal polynomial over the rationals has degree 2.",
  duration_ms: 3,
};

describe("AlgebraicCard", () => {
  it("shows the polynomial and says the vanishing is numerical evidence", () => {
    render(<AlgebraicCard report={base} />);
    expect(screen.getByLabelText("Minimal polynomial")).toBeTruthy();
    expect(screen.getByText(/Degree 2; integer coefficients/)).toBeTruthy();
    expect(screen.getByText(/numerical evidence, not a proof/)).toBeTruthy();
    expect(screen.getByText(/Second algorithm/).textContent).toContain("agrees");
  });

  it("lists each coefficient of a product as integer, rational or irrational", () => {
    const report: AlgebraicReport = {
      ...base,
      action: "product",
      polynomial_latex: null,
      monic_latex: null,
      check: null,
      all_rational: false,
      all_integer: false,
      distinct: true,
      product_coefficients: [
        {
          power: 1,
          latex: "1",
          rational: true,
          integer: true,
          value: "1.0",
          minimal_polynomial_latex: "y - 1",
          degree: 1,
          check,
        },
        {
          power: 0,
          latex: null,
          rational: false,
          integer: false,
          value: "-2.489",
          minimal_polynomial_latex: "16 y^{8} - 128 y^{6}",
          degree: 8,
          check,
        },
      ],
    };
    render(<AlgebraicCard report={report} />);
    expect(screen.getByLabelText("Expanded product")).toBeTruthy();
    expect(screen.getByText("integer")).toBeTruthy();
    expect(screen.getByText("irrational")).toBeTruthy();
    expect(screen.getByText("-2.489")).toBeTruthy();
  });

  it("shows a refusal without a polynomial", () => {
    render(
      <AlgebraicCard
        report={{
          ...base,
          status: "unsupported",
          polynomial_latex: null,
          monic_latex: null,
          degree: null,
          check: null,
          message: "Not an exact algebraic number: it contains the symbol(s) x.",
        }}
      />,
    );
    expect(screen.getByText(/Not an exact algebraic number/)).toBeTruthy();
    expect(screen.queryByText(/integer coefficients with no common factor/)).toBeNull();
  });
});
