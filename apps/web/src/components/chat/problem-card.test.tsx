import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { ProblemCardData, ProblemStatement } from "@/lib/chat-types";
import { ProblemCard } from "./problem-card";

const statement: ProblemStatement = {
  id: "demo",
  title: "A demo problem",
  area: "Calculus of variations",
  kind: "classical",
  objective: "Find the curve of least time.",
  setting: "A bead slides without friction.",
  assumptions: [{ id: "friction", text: "No friction.", alternatives: ["linear drag"] }],
  definitions: ["$s$ is arclength."],
  constraints: ["The curve is regular."],
  questions: ["What is the functional?"],
  generalizations: [{ title: "Drag", change: "Add drag.", caution: "Not covered." }],
  n_hints: 3,
};

function show(card: ProblemCardData, title = "A demo problem") {
  return render(<ProblemCard card={card} title={title} />);
}

describe("ProblemCard", () => {
  it("shows every section of a statement", () => {
    show({ action: "statement", problem: "demo", statement });
    for (const heading of [
      "Objective",
      "Setting",
      "Assumptions",
      "Definitions",
      "Constraints",
      "Questions",
      "Generalizations",
    ]) {
      expect(screen.getByText(heading)).toBeInTheDocument();
    }
    expect(screen.getByText(/Alternatives: linear drag/)).toBeInTheDocument();
    expect(screen.getByText(/Caution:/)).toBeInTheDocument();
  });

  it("labels a hint with its level and the total", () => {
    show({
      action: "hint",
      problem: "demo",
      hint: { level: 2, total: 3, text: "Think of energy." },
    });
    expect(screen.getByText("Hint 2 of 3")).toBeInTheDocument();
    expect(screen.getByText(/Think of energy/)).toBeInTheDocument();
  });

  it("says plainly when the hints have run out", () => {
    show({ action: "hint", problem: "demo", hint: null, exhausted: true, total: 3 });
    expect(screen.getByText(/All 3 hints/)).toBeInTheDocument();
  });

  it("labels a solution as the collection's, not verified here", () => {
    show({
      action: "solution",
      problem: "demo",
      solution: {
        summary: "The extremal is known.",
        key_results: ["Result one"],
        conditions: [],
        method: "By a first integral.",
        verified_by: ["variation, first"],
        notes: [],
      },
    });
    expect(screen.getByText(/Known solution, from the collection/)).toBeInTheDocument();
    expect(screen.getByText(/has not verified it/)).toBeInTheDocument();
    expect(screen.getByText("Key results")).toBeInTheDocument();
  });

  it("lists references and says how many were held back", () => {
    show({
      action: "references",
      problem: "demo",
      references: [{ id: "a", citation: "A. Author, A book", verified: false }],
      withheld: 2,
    });
    expect(screen.getByText(/A. Author, A book/)).toBeInTheDocument();
    expect(screen.getByText(/not verified/)).toBeInTheDocument();
    expect(screen.getByText(/2 further reference\(s\) held back/)).toBeInTheDocument();
  });

  it("says when a name has no stored statement", () => {
    show({ action: "not_stored", query: "a tunnel through the Earth", candidates: [] });
    expect(screen.getByTestId("problem-not-stored")).toHaveTextContent("no stored statement");
  });

  it("lists only the titles an ambiguous name matches", () => {
    show({ action: "ambiguous", query: "isochrone", candidates: ["First title", "Second title"] });
    const box = screen.getByTestId("problem-ambiguous");
    expect(box).toHaveTextContent("First title");
    expect(box).toHaveTextContent("Second title");
    expect(screen.queryByTestId("problem-list")).not.toBeInTheDocument();
  });
});
