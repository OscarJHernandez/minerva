import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { InequalityReport } from "@/lib/chat-types";
import { InequalityCard } from "./inequality-card";

const base: InequalityReport = {
  status: "ok",
  verdict: null,
  method: null,
  method_text: null,
  input_latex: null,
  lhs_latex: "\\log{\\left(x \\right)}",
  rhs_latex: "x - 1",
  relation: "\\le",
  domain: [{ variable: "x", interval_latex: "\\left(0, \\infty\\right)", source: "stated" }],
  counterexample: null,
  points_probed: 0,
  points_skipped: 0,
  probes: [],
  incomplete: false,
  message: "message text",
};

describe("InequalityCard", () => {
  it("names the method of a proof and shows the domain with where it came from", () => {
    render(
      <InequalityCard
        report={{
          ...base,
          verdict: "proved",
          method: "monotone_pieces",
          method_text: "the derivative's roots cut the domain into monotone pieces",
        }}
      />,
    );
    expect(screen.getByText("True on the domain: proved")).toBeInTheDocument();
    expect(screen.getByTestId("inequality-method")).toHaveTextContent(/monotone pieces/);
    expect(screen.getByTestId("inequality-domain")).toHaveTextContent(/stated/);
    expect(screen.queryByTestId("inequality-witness")).not.toBeInTheDocument();
  });

  it("words a sample without a proof as evidence and says how many points were skipped", () => {
    render(
      <InequalityCard
        report={{
          ...base,
          verdict: "numerically_supported",
          points_probed: 60,
          points_skipped: 3,
          probes: ["grid", "near_end"],
        }}
      />,
    );
    expect(screen.getByText(/No violation found: evidence, not a proof/)).toBeInTheDocument();
    expect(screen.queryByText(/proved/)).not.toBeInTheDocument();
    expect(screen.getByTestId("inequality-sample")).toHaveTextContent(
      /60 points probed \(grid, near_end\); 3 skipped/,
    );
  });

  it("shows the exact point of a counterexample, and says when both sides are equal", () => {
    render(
      <InequalityCard
        report={{
          ...base,
          verdict: "counterexample",
          counterexample: {
            substitution: { x: "1" },
            lhs_value: "0",
            rhs_value: "0",
            difference: "0",
            kind: "equal",
            probe: "exact_roots",
          },
        }}
      />,
    );
    expect(screen.getByText("Fails: counterexample")).toBeInTheDocument();
    expect(screen.getByTestId("inequality-witness")).toHaveTextContent(/both sides are equal/);
    expect(screen.getByTestId("inequality-witness")).toHaveTextContent(/exact_roots probe/);
  });

  it("claims nothing when the probes were cut short or the domain is missing", () => {
    render(
      <InequalityCard
        report={{ ...base, status: "not_verified", incomplete: true, domain: [], relation: null }}
      />,
    );
    expect(screen.getByTestId("inequality-incomplete")).toHaveTextContent(/incomplete/);
    expect(screen.queryByText(/proved/)).not.toBeInTheDocument();
    expect(screen.queryByText(/No violation found/)).not.toBeInTheDocument();
  });
});
