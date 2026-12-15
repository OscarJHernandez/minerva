import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { GroupsReport } from "@/lib/chat-types";
import fixture from "./group-card.fixture.json";
import { GroupCard } from "./group-card";

// Reports as the engine returns them (regenerate with the real engine; never edit by hand):
// describe D4, subgroup <(1 2)> of S3, S3 table shaded by <(1 2 3)>, D4 graph, D4 vs Q8, the sign map of S4, Z6 -> Z4,
// faces of a cube in two colours, Sylow of S4, groups of order 15.
const f = fixture as unknown as Record<string, GroupsReport>;
const card = (k: string): GroupsReport => f[k] as GroupsReport;

describe("GroupCard", () => {
  it("describes a group with no controls and says how it was checked", () => {
    const { container } = render(<GroupCard report={card("describe")} />);
    expect(screen.getByRole("region", { name: "Finite group" })).toBeInTheDocument();
    expect(screen.getByText(/Centre:/)).toBeInTheDocument();
    expect(screen.getByText(/not a proof for other groups/i)).toBeInTheDocument();
    expect(screen.getByText("Checked by exhaustive computation")).toBeInTheDocument();
    expect(container.querySelector("button")).toBeNull();
  });

  it("shows a witness when a subgroup is not normal", () => {
    render(<GroupCard report={card("subgroup")} />);
    expect(screen.getByText("Not normal")).toBeInTheDocument();
    expect(screen.getByText(/is not in H/)).toBeInTheDocument();
  });

  it("shades the Cayley table by coset and scrolls inside the card", () => {
    const { container } = render(<GroupCard report={card("table")} />);
    const table = screen.getByRole("table", { name: "Cayley table" });
    expect(within(table).getAllByRole("row")).toHaveLength(7);
    expect(table.closest("div")?.className).toContain("overflow-x-auto");
    expect(container.querySelectorAll("td.bg-accent-soft").length).toBeGreaterThan(0);
    expect(container.querySelectorAll("td.bg-sunk").length).toBeGreaterThan(0);
  });

  it("draws the Cayley graph as SVG with one vertex per element", () => {
    const { container } = render(<GroupCard report={card("graph")} />);
    const svg = screen.getByRole("img", { name: /Cayley graph with 8 vertices/ });
    expect(svg.querySelectorAll("circle")).toHaveLength(8);
    expect(svg.querySelectorAll("line")).toHaveLength(12);
    expect(container.querySelectorAll("marker").length).toBeGreaterThan(0);
  });

  it("names the invariant that tells two groups apart", () => {
    render(<GroupCard report={card("iso")} />);
    expect(screen.getByText(/Not isomorphic: /)).toBeInTheDocument();
  });

  it("shows the kernel, the image and the first isomorphism theorem for a map", () => {
    render(<GroupCard report={card("map")} />);
    expect(screen.getByText(/First isomorphism theorem/)).toBeInTheDocument();
    expect(screen.getByText(/Kernel:/)).toBeInTheDocument();
  });

  it("refuses a map that is not a homomorphism and shows no kernel", () => {
    render(<GroupCard report={card("badmap")} />);
    expect(screen.getByText("Not a homomorphism")).toBeInTheDocument();
    expect(screen.queryByText(/Kernel:/)).toBeNull();
  });

  it("reports a Burnside count with its brute-force confirmation", () => {
    render(<GroupCard report={card("burnside")} />);
    expect(screen.getByText(/Burnside: 10 distinct colourings with 2 colours/)).toBeInTheDocument();
    expect(screen.getByText(/Confirmed by listing every colouring: 10/)).toBeInTheDocument();
  });

  it("shows the Sylow counts and the order derivation with derived steps marked", () => {
    const { unmount } = render(<GroupCard report={card("sylow")} />);
    expect(screen.getAllByText(/actual n/)).toHaveLength(2);
    unmount();
    render(<GroupCard report={card("order")} />);
    expect(screen.getAllByText("derived").length).toBeGreaterThan(0);
    expect(screen.getByText(/OEIS A000001/)).toBeInTheDocument();
  });

  it("typesets group names and elements with KaTeX and shows no raw backticks", () => {
    for (const key of Object.keys(f)) {
      const { container, unmount } = render(<GroupCard report={card(key)} />);
      expect(container.textContent ?? "").not.toContain("`");
      expect(container.querySelector("[data-math-error]")).toBeNull();
      unmount();
    }
    const { container } = render(<GroupCard report={card("describe")} />);
    const heading = screen.getByRole("heading", { level: 3 });
    expect(heading.querySelector(".katex")).not.toBeNull();
    // no literal D_4 or r^2 left in the visible text outside the KaTeX annotations
    const visible = container.cloneNode(true) as HTMLElement;
    visible.querySelectorAll("annotation, .katex-mathml").forEach((n) => n.remove());
    expect(visible.textContent ?? "").not.toMatch(/[A-Za-z]_\d|[a-z]\^\d/);
  });

  it("writes the convention's backticked word as a formula, not as text with backticks", () => {
    render(<GroupCard report={card("describe")} />);
    expect(screen.getByText(/a word is read left to right/)).toBeInTheDocument();
  });
});
