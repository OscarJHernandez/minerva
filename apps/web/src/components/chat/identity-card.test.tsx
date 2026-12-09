import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { IdentityReport } from "@/lib/chat-types";
import { IdentityCard } from "./identity-card";

const base: IdentityReport = {
  status: "ok",
  verdict: null,
  input_latex: null,
  lhs_latex: "\\left(x + y\\right)^{2}",
  rhs_latex: "x^{2} + y^{2}",
  condition: null,
  counterexample: null,
  message: "message text",
};

describe("IdentityCard", () => {
  it("says the check was incomplete when the probes were cut short (V-017)", () => {
    render(
      <IdentityCard
        report={{
          ...base,
          status: "not_verified",
          verification: {
            symbolic_zero: false,
            numeric_points_checked: 12,
            numeric_points_agreed: 12,
            probes_cut_short: true,
            probe_outcome: "cut_short",
            passed: false,
            note: "",
          },
        }}
      />,
    );
    expect(screen.getByTestId("probes-cut-short")).toHaveTextContent(/check incomplete/);
    expect(screen.queryByText(/Equal/)).not.toBeInTheDocument();
  });

  it("adds no probe line to a card without one", () => {
    render(<IdentityCard report={base} />);
    expect(screen.queryByTestId("probes-cut-short")).not.toBeInTheDocument();
  });

  it("shows the exact point where a false identity fails", () => {
    render(
      <IdentityCard
        report={{
          ...base,
          verdict: "not_identity",
          counterexample: {
            substitution: { x: "1", y: "1" },
            lhs_value: "4.0",
            rhs_value: "2.0",
            residual: "2",
            probe: "random",
          },
        }}
      />,
    );
    expect(screen.getByText("Not an identity")).toBeInTheDocument();
    expect(screen.getByTestId("identity-witness")).toHaveTextContent("A point where");
    expect(screen.getByText("message text")).toBeInTheDocument();
  });

  it("says numerical agreement is not a proof, and a proof is a proof", () => {
    const { rerender } = render(
      <IdentityCard report={{ ...base, verdict: "numerically_equal" }} />,
    );
    expect(screen.getByText("Equal: checked numerically, not a proof")).toBeInTheDocument();
    rerender(<IdentityCard report={{ ...base, verdict: "proved_equal" }} />);
    expect(screen.getByText("Equal: proved")).toBeInTheDocument();
    expect(screen.queryByTestId("identity-witness")).not.toBeInTheDocument();
  });

  it("states the condition of a conditional result", () => {
    render(
      <IdentityCard
        report={{
          ...base,
          verdict: "conditional",
          condition: "false in general, but holds if x is positive",
        }}
      />,
    );
    expect(screen.getByTestId("identity-condition")).toHaveTextContent("holds if x is positive");
  });

  it("shows the status, not a verdict, for a refused statement", () => {
    render(
      <IdentityCard
        report={{
          ...base,
          status: "unsupported",
          lhs_latex: null,
          rhs_latex: null,
          message: "Not decided",
        }}
      />,
    );
    expect(screen.queryByText("Not an identity")).not.toBeInTheDocument();
    expect(screen.getByText("Not decided")).toBeInTheDocument();
  });
});

describe("IdentityCard certified enclosure", () => {
  const withCertified = (certified: IdentityReport["counterexample"] extends infer C ? C : never) =>
    ({
      ...base,
      status: "ok",
      verdict: "not_identity",
      counterexample: certified,
    }) as IdentityReport;
  const cx = {
    substitution: { x: "2" },
    lhs_value: "4",
    rhs_value: "5",
    residual: "1",
    probe: "random",
  };

  it("shows the certified enclosure, worded for the point only", () => {
    render(
      <IdentityCard
        report={withCertified({
          ...cx,
          certified: {
            evidence_class: "certified_enclosure",
            scope: "point",
            wording: "certified at these points",
            status: "certified",
            quantity: "lhs - rhs",
            point: { x: "2" },
            excludes_zero: true,
            sign: "negative",
            midpoint: "-1",
            radius: "4.3e-19",
            backend_disagreement: false,
          },
        })}
      />,
    );
    const line = screen.getByTestId("certified-enclosure");
    expect(line.textContent).toContain("certified at these points at x = 2");
    expect(line.textContent).toContain("[-1 ± 4.3e-19]");
    expect(line.textContent).toContain("not a proof for any domain");
  });

  it("shows nothing when there is no certified enclosure or it is not certified", () => {
    const { rerender } = render(<IdentityCard report={withCertified(cx)} />);
    expect(screen.queryByTestId("certified-enclosure")).toBeNull();
    rerender(
      <IdentityCard
        report={withCertified({
          ...cx,
          certified: {
            evidence_class: "certified_enclosure",
            scope: "point",
            wording: "certified at these points",
            status: "inconclusive",
            quantity: "lhs - rhs",
            point: { x: "2" },
            excludes_zero: false,
            backend_disagreement: false,
          },
        })}
      />,
    );
    expect(screen.queryByTestId("certified-enclosure")).toBeNull();
  });
});
