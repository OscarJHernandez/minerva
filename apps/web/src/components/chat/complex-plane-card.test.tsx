import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Card } from "@/lib/chat-types";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "@/lib/complex-plane-types";
import { INTEGRATE, PICTURE } from "../complex/__fixtures__/complex-fixtures";
import { CardView } from "./card-view";
import { MotionRunnerProvider } from "./motion-runner";

const request: ComplexPlaneArgs = {
  action: "picture",
  expression: "1/(z**2+1)",
  format: "text",
  window: { re: [-3, 3], im: [-3, 3] },
};

const card: Card = {
  id: "c1",
  tool: "complex_plane",
  type: "complex_plane",
  title: "Complex plane",
  data: { result: PICTURE, request },
} as Card;

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

function mount(complexPlane?: (r: ComplexPlaneArgs) => Promise<ComplexPlaneResult | null>) {
  return render(
    <MotionRunnerProvider value={{ run: vi.fn(), ...(complexPlane ? { complexPlane } : {}) }}>
      <CardView card={card} />
    </MotionRunnerProvider>,
  );
}

describe("ComplexPlaneCard", () => {
  it("is dispatched by card type and draws the picture with its points", () => {
    mount();
    expect(screen.getByTestId("complex-card")).toBeInTheDocument();
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
    expect(screen.getByTestId("not-evidence")).toHaveTextContent(/not a proof/);
  });

  it("offers no checks where the card cannot post", async () => {
    mount();
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Contour preset" }),
      "circle",
    );
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    expect(screen.getByRole("button", { name: "Integrate ∮ f dz" })).toBeDisabled();
  });

  it("posts a contour to the direct route with the card's own expression and replaces its result", async () => {
    const post = vi
      .fn<(r: ComplexPlaneArgs) => Promise<ComplexPlaneResult | null>>()
      .mockResolvedValue(INTEGRATE);
    mount(post);
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Contour preset" }),
      "circle",
    );
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    await waitFor(() => expect(post).toHaveBeenCalledOnce());
    expect(post.mock.calls[0]![0]).toMatchObject({
      action: "integrate",
      expression: "1/(z**2+1)",
      format: "text",
      contour: { kind: "circle" },
    });
    expect(post.mock.calls[0]![0].window).toBeUndefined();
    expect(await screen.findByTestId("quadrature")).toHaveTextContent(/3\.14159/);
    // the picture stays: the answer had no grid
    expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
  });

  it("shows the message of a failed post", async () => {
    const { ApiError } = await import("@/lib/api");
    const post = vi.fn().mockRejectedValue(new ApiError(502, "The engine is busy."));
    mount(post);
    await userEvent.selectOptions(
      screen.getByRole("combobox", { name: "Contour preset" }),
      "circle",
    );
    await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
    await userEvent.click(screen.getByRole("button", { name: "Integrate ∮ f dz" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The engine is busy.");
  });

  it("shows a stored integral with its contour drawn, as a card that came back from the server", () => {
    const stored: Card = {
      ...card,
      data: {
        result: INTEGRATE,
        request: {
          ...request,
          action: "integrate",
          contour: { kind: "circle", center: [0, 1], radius: 1 },
        },
      },
    } as Card;
    render(<CardView card={stored} />);
    // no grid on the stored result and no window on the request's integrate action beyond what it kept
    expect(screen.getByTestId("quadrature")).toBeInTheDocument();
  });

  describe("a card stored with text numbers, and a card with no window", () => {
    const stringRequest = {
      action: "picture",
      expression: "1/(z**2+1)",
      format: "text",
      window: { re: ["-3", "3"], im: ["-3", "3"] },
    } as unknown as ComplexPlaneArgs;

    it("draws the ticks of a window that arrived as text, and lets the contour be checked", async () => {
      const post = vi
        .fn<(r: ComplexPlaneArgs) => Promise<ComplexPlaneResult | null>>()
        .mockResolvedValue(INTEGRATE);
      render(
        <MotionRunnerProvider value={{ run: vi.fn(), complexPlane: post }}>
          <CardView card={{ ...card, data: { result: PICTURE, request: stringRequest } } as Card} />
        </MotionRunnerProvider>,
      );
      const fig = screen.getByTestId("complex-figure");
      const ticks = Array.from(fig.querySelectorAll("text")).map((t) => t.textContent);
      expect(ticks).toContain("-2");
      expect(ticks).toContain("2");
      await userEvent.selectOptions(
        screen.getByRole("combobox", { name: "Contour preset" }),
        "circle",
      );
      await userEvent.click(screen.getByRole("button", { name: "Use this position" }));
      expect(screen.getByRole("button", { name: "Integrate ∮ f dz" })).toBeEnabled();
    });

    it("draws a hand-written contour whose numbers arrived as text", () => {
      const stored = {
        ...stringRequest,
        action: "integrate",
        contour: { kind: "circle", center: ["0", "1"], radius: "1" },
      } as unknown as ComplexPlaneArgs;
      render(<CardView card={{ ...card, data: { result: INTEGRATE, request: stored } } as Card} />);
      expect(screen.getByTestId("quadrature")).toBeInTheDocument();
      expect(screen.getAllByTestId("contour-path").length).toBeGreaterThan(0);
    });

    it("frames the contour and lists the winding numbers as text when no window was given", () => {
      const noWindow = {
        action: "integrate",
        expression: "1/(z**2+1)",
        format: "text",
        contour: { kind: "circle", center: ["0", "1"], radius: "1" },
      } as unknown as ComplexPlaneArgs;
      const result: ComplexPlaneResult = {
        ...INTEGRATE,
        points: [
          { kind: "pole", re: 0, im: 1, order: 1 },
          { kind: "pole", re: 0, im: -1, order: 1 },
        ],
      };
      render(<CardView card={{ ...card, data: { result, request: noWindow } } as Card} />);
      expect(screen.getByTestId("complex-figure")).toBeInTheDocument();
      expect(screen.getAllByTestId("point-marker")).toHaveLength(2);
      expect(screen.getByTestId("framed-note")).toHaveTextContent(/not a window you chose/);
      const list = screen.getByTestId("winding-list");
      expect(list).toHaveTextContent(/About the pole 0 \+ 1i: 1/);
      expect(list).toHaveTextContent(/About the pole 0 − 1i: 0/);
    });

    it("says which values the assistant chose, from the card's provenance", () => {
      render(
        <CardView
          card={
            {
              ...card,
              data: {
                result: PICTURE,
                request,
                provenance: {
                  who: "assistant",
                  values: ["-3", "3"],
                  label: "window, contour or numbers assumed by the assistant",
                },
              },
            } as Card
          }
        />,
      );
      const note = screen.getByTestId("assumed-note");
      expect(note).toHaveTextContent(/assumed by the assistant/);
      expect(note).toHaveTextContent("Not written by you: -3, 3");
    });

    it("shows no label for values the user wrote", () => {
      render(
        <CardView
          card={
            {
              ...card,
              data: {
                result: PICTURE,
                request,
                provenance: { who: "user", values: [], label: null },
              },
            } as Card
          }
        />,
      );
      expect(screen.queryByTestId("assumed-note")).toBeNull();
    });
  });
});
