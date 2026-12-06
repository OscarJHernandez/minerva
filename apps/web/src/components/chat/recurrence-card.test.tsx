import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { Card, RecurrenceChecks, RecurrenceReport } from "@/lib/chat-types";
import { CardView } from "./card-view";
import { RecurrenceCard } from "./recurrence-card";

const verification = {
  symbolic_zero: true,
  numeric_points_checked: 93,
  numeric_points_agreed: 93,
  passed: true,
  note: "",
};
const checks: RecurrenceChecks = {
  iteration: verification,
  samples: 3,
  method: "boundary_system",
  first_index: 0,
  independent_constants: null,
  symbolic_recurrence: true,
  symbolic_conditions: true,
  note: "",
};

// The gambler's-ruin report as the engine returns it (abridged to the fields the card reads).
const gambler: RecurrenceReport = {
  status: "ok",
  reason: null,
  sequence: "P",
  index: "m",
  equation_latex: "P_{m} = p P_{m + 1} + q P_{m - 1} + r P_{m}",
  given_latex: ["r = - p - q + 1"],
  recurrence_latex: "- p P_{m + 1} - q P_{m - 1} + \\left(p + q\\right) P_{m} = 0",
  order: 2,
  homogeneous: true,
  characteristic_latex: "- p x^{2} + p x + q x - q = 0",
  roots_latex: ["1", "\\frac{q}{p}"],
  conditions_latex: ["P_{0} = 0", "P_{N} = 1"],
  kind: "particular",
  constants: [],
  result_latex: "P_{m} = \\frac{p^{N - m} \\left(p^{m} - q^{m}\\right)}{p^{N} - q^{N}}",
  restrictions_latex: ["p \\neq q", "p^{N} - q^{N} \\neq 0"],
  restrictions_complete: true,
  special_cases: [
    {
      relation_latex: "p = q",
      status: "ok",
      reason: null,
      kind: "particular",
      result_latex: "P_{m} = \\frac{m}{N}",
      constants: [],
      restrictions_latex: [],
      checks,
      verification,
      message: "",
    },
  ],
  checks,
  verification,
  convention: "Conditions and relations between parameters are the user's.",
  message: "Checked by solving the recurrence.",
  duration_ms: 0,
};

describe("RecurrenceCard", () => {
  it("shows the solution, where it is valid, the special case and how it was checked", () => {
    render(<RecurrenceCard report={gambler} />);
    const text = document.body.textContent ?? "";
    expect(text).toContain("Solved, proved and checked");
    expect(text).toContain("with your conditions");
    expect(text).toContain("Holds given your relations");
    expect(text).toContain("Where the formula does not apply");
    expect(text).toContain("93 of 93 values agreed");
    expect(screen.getByTestId("restrictions")).toBeInTheDocument();
  });

  it("a family says its constants are arbitrary", () => {
    const family: RecurrenceReport = {
      ...gambler,
      given_latex: [],
      conditions_latex: [],
      kind: "family",
      constants: ["C_{1}", "C_{2}"],
      result_latex: "F_{n} = C_{1} + C_{2} n",
      restrictions_latex: [],
      special_cases: [],
      checks: { ...checks, method: "family_iteration", independent_constants: true },
    };
    render(<RecurrenceCard report={family} />);
    const text = document.body.textContent ?? "";
    expect(text).toContain("General solution (a family)");
    expect(text).toContain("are arbitrary constants: give 2 more conditions");
  });

  it("a refusal shows its message and no formula of a result", () => {
    const refused: RecurrenceReport = {
      ...gambler,
      status: "unsupported",
      reason: "nonlinear",
      result_latex: null,
      special_cases: [],
      restrictions_latex: [],
      message: "The recurrence is not linear in the terms of the sequence.",
    };
    render(<RecurrenceCard report={refused} />);
    const text = document.body.textContent ?? "";
    expect(text).toContain("not linear");
    expect(text).not.toContain("Solution");
    expect(screen.queryByTestId("restrictions")).toBeNull();
  });

  it("the card's one number names the solution", () => {
    const card = {
      id: "c",
      tool: "solve_recurrence",
      type: "recurrence",
      title: "Recurrence",
      data: gambler,
      number: 3,
    } as unknown as Card;
    render(<CardView card={card} />);
    const numbers = screen.getAllByTestId("equation-number").map((e) => e.textContent);
    expect(numbers).toEqual(["(3)"]);
  });
});
