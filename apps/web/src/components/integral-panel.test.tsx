import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { okIntegral } from "@/test/fixtures";
import { IntegralPanel } from "./integral-panel";

describe("IntegralPanel", () => {
  it("shows the verified antiderivative and how it was checked", () => {
    render(<IntegralPanel result={okIntegral} />);
    expect(screen.getByText("Integrated, numerically checked")).toBeInTheDocument();
    expect(screen.getByLabelText("Result")).toBeInTheDocument();
    expect(screen.getByText(/12 of 12 sample points agree/)).toBeInTheDocument();
    expect(screen.getByText(/real and imaginary/)).toBeInTheDocument();
    expect(screen.getByText(/simplifies to 0/)).toBeInTheDocument();
    expect(screen.getByText(/arbitrary constant/)).toBeInTheDocument();
  });

  it("never shows an antiderivative that is unsupported or unverified", () => {
    for (const status of [
      "unsupported",
      "not_verified",
      "parse_error",
      "resource_limit",
    ] as const) {
      const { unmount } = render(
        <IntegralPanel
          result={{
            ...okIntegral,
            status,
            result_latex: "SHOULD-NOT-APPEAR",
            result_text: "SHOULD-NOT-APPEAR",
            verification: null,
            message: "Explained here.",
          }}
        />,
      );
      expect(screen.queryByLabelText("Result")).not.toBeInTheDocument();
      expect(screen.queryByText(/SHOULD-NOT-APPEAR/)).not.toBeInTheDocument();
      expect(screen.getByText("Explained here.")).toBeInTheDocument();
      unmount();
    }
  });

  it("says when the symbolic check could not establish the result", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          verification: { ...okIntegral.verification!, symbolic_zero: false, branches_checked: 2 },
        }}
      />,
    );
    expect(screen.getByText(/Not established/)).toBeInTheDocument();
    expect(screen.getByText(/over 2 cases/)).toBeInTheDocument();
  });

  it("shows a definite value with its quadrature check and approximation", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          definite: true,
          lower_latex: "0",
          upper_latex: "\\pi",
          result_latex: "2",
          numeric: "2.0",
          verification: null,
          quadrature: { method: "q", points_checked: 1, points_agreed: 1, passed: true, note: "" },
        }}
      />,
    );
    expect(screen.getByText("Value")).toBeInTheDocument();
    expect(screen.getByText(/≈ 2\.0/)).toBeInTheDocument();
    expect(screen.getByText(/1 of 1 sample agree with independent numerical/)).toBeInTheDocument();
  });

  it("lists the conditions and shows no value when they are not satisfied", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          status: "conditions_not_satisfied",
          definite: true,
          result_latex: "SHOULD-NOT-APPEAR",
          numeric: "SHOULD-NOT-APPEAR",
          conditions_latex: ["a > 0"],
          verification: null,
          message: "Declare them.",
        }}
      />,
    );
    expect(screen.getByText("Conditions not satisfied")).toBeInTheDocument();
    expect(screen.getByText("Needs")).toBeInTheDocument();
    expect(screen.queryByLabelText("Result")).not.toBeInTheDocument();
    expect(screen.queryByText(/SHOULD-NOT-APPEAR/)).not.toBeInTheDocument();
  });

  it("labels a Leibniz representation and never shows it as the result", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          definite: true,
          verification: null,
          result_latex: null,
          result_text: null,
          result_kind: "representation",
          parameter: "t",
          representation_latex: "\\int_{0}^{1} x\\, dx",
          leibniz: {
            parameter: "t",
            upper_term_latex: "0",
            lower_term_latex: "0",
            integral_latex: "\\int_{0}^{1} x\\, dx",
            integral_evaluated: false,
            integral_value_latex: null,
            established: ["the integrand is continuous"],
            verification: {
              method: "finite difference",
              points_checked: 6,
              points_agreed: 6,
              passed: true,
              note: "",
            },
          },
        }}
      />,
    );
    expect(screen.queryByLabelText("Result")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Representation")).toBeInTheDocument();
    expect(screen.getByText(/not a closed form/)).toBeInTheDocument();
    expect(screen.getByText(/6 of 6 parameter values agree/)).toBeInTheDocument();
  });
});

describe("IntegralPanel: improper integrals", () => {
  const improper = {
    requested_kind: "principal_value" as const,
    verdict: "pv_only" as const,
    ordinary_verdict: "diverges" as const,
    condition_latex: null,
    points: [
      {
        location_latex: "0",
        role: "interior" as const,
        verdict: "diverges" as const,
        leading_latex: "1\\,|x - c|^{-1}",
        test: "comparison",
      },
    ],
    reason_code: null,
    reason: "",
    method: "",
  };

  it("labels a principal value as one, and never as the value of the integral", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          definite: true,
          integral_kind: "principal_value",
          improper,
          result_latex: "\\ln 2",
          result_text: "log(2)",
          verification: null,
        }}
      />,
    );
    expect(
      screen.getByText(/Cauchy principal value \(not the value of the integral\)/),
    ).toBeInTheDocument();
    expect(screen.getByText(/Diverges as an ordinary integral/)).toBeInTheDocument();
    expect(screen.queryByText("Value")).not.toBeInTheDocument();
  });

  it("shows a divergence verdict with no value", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          status: "unsupported",
          result_latex: null,
          result_text: null,
          verification: null,
          improper: { ...improper, verdict: "diverges", ordinary_verdict: null },
        }}
      />,
    );
    expect(screen.getByTestId("improper-block")).toHaveTextContent("Diverges");
    expect(screen.queryByLabelText("Result")).not.toBeInTheDocument();
  });

  it("states whether the user's value agrees without showing the verified one", () => {
    render(
      <IntegralPanel
        result={{
          ...okIntegral,
          result_latex: null,
          result_text: null,
          verification: null,
          claimed_latex: "1",
          claim_verdict: "differs",
        }}
      />,
    );
    expect(screen.getByTestId("claim-verdict")).toHaveTextContent(
      "Differs from the verified value",
    );
  });
});
