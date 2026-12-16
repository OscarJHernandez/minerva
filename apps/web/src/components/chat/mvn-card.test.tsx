import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { MotionRunnerProvider } from "./motion-runner";
import type { Card, MvnReason, MvnResult } from "@/lib/chat-types";
import { CardView } from "./card-view";
import { MVN_REASON_TEXT, MvnCard } from "./mvn-card";

const ok: MvnResult = {
  status: "ok",
  action: "density",
  reason: null,
  message: "numerically checked",
  variables: ["x", "y"],
  mean_text: ["1", "-2"],
  mean_latex: ["1", "-2"],
  covariance_text: [
    ["4", "1"],
    ["1", "2"],
  ],
  covariance_latex: [
    ["4", "1"],
    ["1", "2"],
  ],
  density_text: "",
  density_latex: "\\frac{1}{2 \\pi \\sqrt{7}}",
  correlation_text: "",
  correlation_latex: "",
  input_mean_text: ["1", "-2"],
  input_covariance_text: [
    ["4", "1"],
    ["1", "2"],
  ],
  checks: [
    {
      kind: "normalisation",
      method: "SciPy quadrature of the printed density over the plane",
      points_checked: 1,
      points_agreed: 1,
      passed: true,
      note: "",
    },
  ],
  conditions: [],
  premises: [],
  evidence: "identity",
  duration_ms: 10,
};

describe("MvnCard", () => {
  it("shows the mean, the covariance, the density and how many points agreed", () => {
    render(<MvnCard result={ok} />);
    const text = document.body.textContent ?? "";
    expect(text).toContain("Numerically checked");
    expect(screen.getByTestId("distribution")).toBeInTheDocument();
    expect(screen.getByLabelText("Mean")).toBeInTheDocument();
    expect(screen.getByLabelText("Covariance")).toBeInTheDocument();
    expect(screen.getByLabelText("Density")).toBeInTheDocument();
    expect(screen.getByTestId("checks")).toHaveTextContent(/1 of 1 agree/);
    expect(screen.getByTestId("checks")).toHaveTextContent(/not a proof/);
    expect(screen.queryByTestId("premises")).not.toBeInTheDocument();
    expect(screen.queryByTestId("assumed-note")).not.toBeInTheDocument();
    expect(text).not.toContain("proved");
  });

  it("says Bivariate only for two components and Multivariate otherwise", () => {
    const { unmount } = render(<MvnCard result={ok} />);
    expect(screen.getByRole("heading", { level: 3 })).toHaveTextContent(/^Bivariate Normal/);
    unmount();
    const three: MvnResult = {
      ...ok,
      variables: ["x", "y", "z"],
      mean_latex: ["0", "0", "0"],
      input_mean_text: ["0", "0", "0"],
    };
    render(<MvnCard result={three} />);
    const heading = screen.getByRole("heading", { level: 3 });
    expect(heading).toHaveTextContent(/^Multivariate Normal/);
    expect(heading).not.toHaveTextContent("Bivariate");
  });

  it("the moments card shows the correlation", () => {
    render(
      <MvnCard
        result={{ ...ok, action: "moments", density_latex: "", correlation_latex: "\\frac{1}{2}" }}
      />,
    );
    expect(screen.getByLabelText("Correlation")).toBeInTheDocument();
    expect(screen.queryByLabelText("Density")).not.toBeInTheDocument();
  });

  it("shows product and log likelihood under their sampling premises", () => {
    render(
      <MvnCard
        result={{
          ...ok,
          action: "iid_likelihood",
          density_latex: "",
          likelihood_latex: "\\prod_{i=1}^{n} f(x_i,y_i)",
          log_likelihood_latex: "\\sum_{i=1}^{n} \\log f(x_i,y_i)",
          evidence: "conditional",
          premises: ["the pairs are independent and identically distributed"],
          conditions: [
            {
              latex: "\\text{the pairs are independent and identically distributed}",
              established: false,
              how: "stated for this sample",
            },
          ],
          checks: [
            {
              ...ok.checks[0]!,
              kind: "iid_likelihood",
              method:
                "Product and centered-sum log likelihood against independent joint densities on sampled pairs",
              points_checked: 4,
              points_agreed: 4,
            },
          ],
          message:
            "The product and log likelihood agreed with independent numerical joint densities at sampled values.",
        }}
      />,
    );
    expect(screen.getByLabelText("Likelihood", { exact: true })).toBeVisible();
    expect(screen.getByLabelText("Log likelihood", { exact: true })).toBeVisible();
    expect(screen.queryByLabelText("Density")).not.toBeInTheDocument();
    expect(screen.getByTestId("premises")).toHaveTextContent(
      /independent and identically distributed/,
    );
    expect(screen.getByTestId("checks")).toHaveTextContent(/independent numerical joint densities/);
    expect(screen.getByTestId("checks")).toHaveTextContent(/4 of 4 agree/);
    expect(screen.getByTestId("checks")).not.toHaveTextContent(/quadrature/);
  });

  it("places the server-numbered likelihood equations beside their own formulas", () => {
    const card: Card = {
      id: "iid-card",
      tool: "multivariate_normal",
      type: "multivariate_normal",
      title: "Bivariate Normal",
      numbers: { likelihood: 7, log_likelihood: 8 },
      data: {
        result: {
          ...ok,
          action: "iid_likelihood",
          density_latex: "",
          likelihood_latex: "\\prod_{i=1}^{N} \\exp(a_i)",
          log_likelihood_latex: "\\sum_{i=1}^{N} a_i",
          message: "Numerically checked at sampled pairs.",
          checks: [],
        },
        request: {},
      },
    };
    render(<CardView card={card} />);
    const likelihood = screen.getByLabelText("Likelihood", { exact: true });
    const logLikelihood = screen.getByLabelText("Log likelihood", { exact: true });
    expect(likelihood.closest(".flex.items-baseline")).toHaveTextContent("(7)");
    expect(logLikelihood.closest(".flex.items-baseline")).toHaveTextContent("(8)");
    expect(screen.getAllByTestId("equation-number").map((node) => node.textContent)).toEqual([
      "(7)",
      "(8)",
    ]);
  });

  it("a one-dimensional result is a variance, not a matrix", () => {
    render(
      <MvnCard
        result={{
          ...ok,
          action: "marginal",
          variables: ["x"],
          mean_latex: ["1"],
          covariance_latex: [["4"]],
          density_latex: "",
        }}
      />,
    );
    expect(document.body.textContent).toContain("Marginal distribution".toLowerCase());
    expect(screen.getByLabelText("Covariance").innerHTML).not.toContain("pmatrix");
  });

  it("a result that holds given a condition says so and lists the condition", () => {
    const conditional: MvnResult = {
      ...ok,
      evidence: "conditional",
      premises: ["\\det\\Sigma = s_1 s_2 - c^2 > 0 (not established by the declared assumptions)"],
      conditions: [
        {
          latex: "\\det\\Sigma = s_{1} s_{2} - c^{2} > 0",
          established: false,
          how: "positive definiteness is not decided by the declared assumptions",
        },
      ],
    };
    render(<MvnCard result={conditional} />);
    expect(document.body.textContent).toContain("Holds given a premise");
    expect(screen.getByTestId("premises")).toHaveTextContent(/Holds only given/);
    expect(screen.getByTestId("premises")).toHaveTextContent(/not decided by the declared/);
  });

  it("a mean and covariance the user never wrote are labelled as the assistant's", () => {
    render(
      <MvnCard
        result={ok}
        provenance={{
          who: "assistant",
          values: ["0"],
          label: "mean and covariance assumed by the assistant",
        }}
      />,
    );
    const note = screen.getByTestId("assumed-note");
    expect(note).toHaveTextContent(/assumed by the assistant/);
    expect(note).toHaveTextContent(/Not written by you: 0/);
  });

  it("values the user wrote carry no label", () => {
    render(<MvnCard result={ok} provenance={{ who: "user", values: [], label: null }} />);
    expect(screen.queryByTestId("assumed-note")).not.toBeInTheDocument();
  });

  it("every reason has plain words, and a refusal shows no formula of a result", () => {
    const reasons: MvnReason[] = [
      "dimension_unsupported",
      "not_symmetric",
      "not_positive_definite",
      "singular_covariance",
      "map_singular",
      "independence_not_declared",
      "sample_size_invalid",
      "sample_index_unavailable",
      "variables_missing",
      "index_invalid",
      "parse_error",
      "verification_failed",
      "resource_limit",
    ];
    expect(Object.keys(MVN_REASON_TEXT).sort()).toEqual([...reasons].sort());
    for (const reason of reasons) {
      const { unmount } = render(
        <MvnCard
          result={{
            ...ok,
            status: "unsupported",
            reason,
            message: "the engine's own words",
            variables: [],
            mean_latex: [],
            covariance_latex: [],
            density_latex: "",
            checks: [],
            evidence: null,
          }}
        />,
      );
      const refusal = screen.getByTestId("refusal");
      expect(refusal).toHaveTextContent(MVN_REASON_TEXT[reason]);
      expect(refusal).toHaveTextContent(/No result is shown/);
      expect(screen.queryByTestId("distribution")).not.toBeInTheDocument();
      expect(screen.queryByTestId("checks")).not.toBeInTheDocument();
      unmount();
    }
  });

  it("is drawn for a card of type multivariate_normal", () => {
    const card: Card = {
      id: "c1",
      tool: "multivariate_normal",
      type: "multivariate_normal",
      title: "Bivariate Normal",
      data: { result: ok, request: {} },
    };
    render(<CardView card={card} />);
    expect(screen.getByRole("region")).toBeInTheDocument();
    expect(screen.getByTestId("distribution")).toBeInTheDocument();
  });
});

describe("MvnCard contours", () => {
  function mount(result = ok) {
    const plot = vi.fn().mockResolvedValue(undefined);
    render(
      <MotionRunnerProvider value={{ run: vi.fn(), plot }}>
        <MvnCard result={result} />
      </MotionRunnerProvider>,
    );
    return plot;
  }

  it("asks for the probabilities (none prefilled) and posts the numeric model with them", async () => {
    const plot = mount();
    fireEvent.click(screen.getByRole("button", { name: "Contours" }));
    const input = screen.getByPlaceholderText("e.g. 0.5, 0.9") as HTMLInputElement;
    expect(input.value).toBe("");
    fireEvent.click(screen.getByRole("button", { name: "Draw contours" }));
    expect(plot).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/at least one probability/);
    fireEvent.change(input, { target: { value: "0.5, 0.9" } });
    fireEvent.click(screen.getByRole("button", { name: "Draw contours" }));
    expect(plot).toHaveBeenCalledWith({
      contour: {
        mean: ["1", "-2"],
        covariance: [
          ["4", "1"],
          ["1", "2"],
        ],
        probabilities: ["0.5", "0.9"],
      },
    });
  });

  it("refuses a probability outside (0, 1) without calling the server", () => {
    const plot = mount();
    fireEvent.click(screen.getByRole("button", { name: "Contours" }));
    fireEvent.change(screen.getByPlaceholderText("e.g. 0.5, 0.9"), { target: { value: "1.5" } });
    fireEvent.click(screen.getByRole("button", { name: "Draw contours" }));
    expect(plot).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/strictly between 0 and 1/);
  });

  it("has no Contours button for a symbolic model", () => {
    mount({ ...ok, input_mean_text: ["m_1", "m_2"] });
    expect(screen.queryByRole("button", { name: "Contours" })).not.toBeInTheDocument();
  });
});

describe("MvnCard plot of a marginal or conditional", () => {
  const marginal: MvnResult = {
    ...ok,
    action: "marginal",
    variables: ["x"],
    mean_text: ["1"],
    mean_latex: ["1"],
    covariance_text: [["4"]],
    covariance_latex: [["4"]],
  };

  it("plots the verified one-dimensional result as a Normal with its own mean and variance", () => {
    const plot = vi.fn().mockResolvedValue(undefined);
    render(
      <MotionRunnerProvider value={{ run: vi.fn(), plot }}>
        <MvnCard result={marginal} />
      </MotionRunnerProvider>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Plot this density" }));
    expect(plot).toHaveBeenCalledWith({
      curves: [{ family: "normal", parametrization: "variance", parameters: { mu: "1", v: "4" } }],
    });
  });

  it("offers it for neither a symbolic result nor the two-dimensional density", () => {
    const plot = vi.fn();
    const { rerender } = render(
      <MotionRunnerProvider value={{ run: vi.fn(), plot }}>
        <MvnCard result={{ ...marginal, mean_text: ["m"] }} />
      </MotionRunnerProvider>,
    );
    expect(screen.queryByRole("button", { name: "Plot this density" })).not.toBeInTheDocument();
    rerender(
      <MotionRunnerProvider value={{ run: vi.fn(), plot }}>
        <MvnCard result={ok} />
      </MotionRunnerProvider>,
    );
    expect(screen.queryByRole("button", { name: "Plot this density" })).not.toBeInTheDocument();
  });
});
