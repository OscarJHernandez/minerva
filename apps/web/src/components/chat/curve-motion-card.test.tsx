import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { CurveMotionReport } from "@/lib/chat-types";
import { CurveMotionCard } from "./curve-motion-card";

const base: CurveMotionReport = {
  status: "ok",
  action: "time",
  result_kind: "numeric",
  result_latex: null,
  value_latex: "1.8138",
  representation_latex: null,
  metric_note: "Euclidean metric in Cartesian coordinates (no metric given)",
  times: [],
  length: null,
  verdict: null,
  spread_relative: null,
  symbolic_leg: null,
  conditions: [],
  checks: [
    { name: "quadrature", passed: true, relative_difference: 1e-12, detail: "" },
    { name: "equation of motion", passed: true, relative_difference: 2e-10, detail: "" },
  ],
  reason: null,
  message: "",
  duration_ms: 9,
};

describe("CurveMotionCard", () => {
  it("shows a time with both legs and limits it to this curve", () => {
    render(<CurveMotionCard report={base} />);
    expect(screen.getByTestId("curve-value")).toBeTruthy();
    expect(screen.getByText(/this curve only/)).toBeTruthy();
    expect(screen.getByLabelText("Checks").textContent).toContain("equation of motion");
  });

  it("shows the time integral as a formulation", () => {
    render(
      <CurveMotionCard
        report={{
          ...base,
          action: "time_integral",
          result_kind: "representation",
          value_latex: null,
          representation_latex: "\\int_0^1 f\\,du",
          checks: [],
        }}
      />,
    );
    expect(screen.getByTestId("formulation").textContent).toContain("formulated, not evaluated");
  });

  it("calls isochrony evidence and never a proof", () => {
    render(
      <CurveMotionCard
        report={{
          ...base,
          action: "isochrony",
          result_kind: "verdict",
          value_latex: null,
          verdict: "consistent_with_isochrony",
          spread_relative: 1e-9,
        }}
      />,
    );
    expect(screen.getByTestId("curve-verdict").textContent).toContain("not a proof");
  });

  it("names no winner when the times are equal to the accuracy of the check", () => {
    render(
      <CurveMotionCard
        report={{
          ...base,
          action: "compare",
          result_kind: "verdict",
          value_latex: null,
          verdict: "equal_within_the_check",
          notes: ["'back' was given backwards", "Assumed by the assistant: g = 9.81."],
        }}
      />,
    );
    expect(screen.getByTestId("curve-verdict").textContent).toContain("none of these candidates");
    expect(screen.getByTestId("curve-verdict").textContent).not.toContain("fastest");
    expect(screen.getByLabelText("How the input was read").textContent).toBe(
      "'back' was given backwards",
    );
  });

  it("shows where the mass comes to rest when the end is out of reach", () => {
    render(
      <CurveMotionCard
        report={{
          ...base,
          status: "conditions_not_satisfied",
          reason: "energy_not_sufficient",
          message: "the mass comes to rest at u = 0.5",
          value_latex: null,
        }}
      />,
    );
    expect(screen.getByText(/comes to rest at u = 0.5/)).toBeTruthy();
  });

  it("never calls a curve optimal in a comparison", () => {
    render(
      <CurveMotionCard
        report={{
          ...base,
          action: "compare",
          result_kind: "verdict",
          value_latex: null,
          verdict: "fastest_of_these_candidates",
        }}
      />,
    );
    expect(screen.getByTestId("curve-verdict").textContent).toContain("no curve is called optimal");
  });
});
